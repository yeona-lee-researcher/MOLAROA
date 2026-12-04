"""Replay the archived author's R random inputs through the Python DOC-M engine.

The bundled fixture contains only parameter draws and the post-parameter R RNG
state. Python regenerates all annual uniforms and calculates all outcomes.
With --rscript, also regenerate the fixture and reference table from source.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

if __package__:
    from .replay import historical_inputs, locate_workspace
else:
    from replay import historical_inputs, locate_workspace


def r_uniforms(state, shape):
    """Convert the 624 Mersenne Twister state words to R's uniform scale."""
    generator = np.random.RandomState()
    generator.set_state(("MT19937", state[2:].astype(np.uint32), int(state[1]), 0, 0.0))
    words = generator.randint(0, 2**32, size=shape, dtype=np.uint32)
    values = words.astype(float) / 2**32
    values[words == 0] = 0.5 / 2**32
    return values


def sample_in_r_order(weights, uniforms):
    """R's sample(size=1, prob=...) traverses states in descending weight order."""
    order = np.argsort(-weights, axis=1, kind="stable")
    sorted_weights = np.take_along_axis(weights, order, axis=1)
    probabilities = sorted_weights / sorted_weights.sum(axis=1, keepdims=True)
    boundaries = probabilities.cumsum(axis=1)
    boundaries[:, -1] = 1.0
    selected = (uniforms[:, None] > boundaries).sum(axis=1)
    return order[np.arange(len(order)), selected]


def generate_fixture(rscript, workspace, output):
    """Export stochastic inputs only and preserve the original R output independently."""
    script = Path(__file__).with_name("reference_default.R")
    source = workspace / "DOC-M-Model-Development-and-Validation"
    with TemporaryDirectory() as temp:
        exchange = Path(temp)
        env = dict(os.environ, DOCM_SOURCE=str(source), DOCM_AUDIT=str(exchange))
        subprocess.run([rscript, str(script)], env=env, check=True)
        pack_fixture(exchange, output)


def pack_fixture(exchange, output):
    """Compact R's exported coefficient matrices and verify the entire uniform stream."""
    arrays = {}
    for path in exchange.glob("*.csv"):
        if path.stem == "r_default":
            continue
        arrays[path.stem] = np.loadtxt(path, delimiter=",")
    state = arrays["rng_state"].astype(np.int64)
    arrays["rng_state"] = state
    original = np.fromfile(exchange / "uniforms.bin", dtype="<f8")
    regenerated = r_uniforms(state, original.shape)
    np.testing.assert_array_equal(regenerated, original)
    np.savez_compressed(output / "r_parameters.npz", **arrays)
    shutil.copyfile(exchange / "r_default.csv", output / "r_default.csv")


def paired_inputs(workspace, fixtures):
    """Load historical parameters and common uniforms independently of outcomes."""
    sys.path.insert(0, str(workspace / "python"))
    from decision_garden.docm import DocmConfig, run_model
    from decision_garden.docm.inputs import DEMOS
    from decision_garden.docm.parameters import ParameterDraws
    from decision_garden.docm import simulation

    source = workspace / "DOC-M-Model-Development-and-Validation"
    inputs = historical_inputs(source)
    config = DocmConfig(seed=1234, n_sim=10, n_cycle=5, n_loop=1)
    with np.load(fixtures / "r_parameters.npz") as values:
        mortality = {}
        used = {"trends", "hce", "hrqol", "rng_state"}
        for cause in ("other", "stroke", "chd", "dm"):
            names = [f"{cause}_{group}" for group in DEMOS]
            mortality[cause] = np.stack([values[name].T for name in names], axis=2)
            used.update(names)
        events = {name: values[name] for name in values.files if name not in used}
        draws = ParameterDraws(mortality, values["trends"].T, values["hce"].T,
                               values["hrqol"].T, events)
        shape = (config.n_sim, config.n_cycle, len(inputs.participants))
        uniforms = r_uniforms(values["rng_state"], shape)
    return inputs, config, draws, uniforms


def run_paired(inputs, config, draws, uniforms):
    """Run native equations with the original R ordering of transition intervals."""
    from decision_garden.docm import run_model, simulation
    with patch.object(simulation, "sample_states", sample_in_r_order):
        return run_model(config, inputs, uniforms=uniforms, parameter_draws=draws)


def paired_replay(workspace, output, *, fixture=None):
    """Recalculate the original 168 population estimates and limits, then check them."""
    fixtures = fixture or output
    inputs, config, draws, uniforms = paired_inputs(workspace, fixtures)
    shape = uniforms.shape
    result = run_paired(inputs, config, draws, uniforms)
    keys = ["Year", "Outcome", "RE"]
    estimates = ["mean", "LL", "UL"]
    reference = pd.read_csv(fixtures / "r_default.csv")
    expected = reference.set_index(keys)[estimates].sort_index()
    computed = result.summary.set_index(keys)[estimates].sort_index()
    pd.testing.assert_index_equal(computed.index, expected.index)
    differences = (computed - expected).abs()
    result.summary.to_csv(output / "python_r_stream.csv", index=False)
    tolerance = 1e-10
    report = {
        "records": shape[2], "annual_updates": int(uniforms.size), "draws": shape[0],
        "annual_cycles": shape[1], "population_rows": len(expected),
        "statistics_compared": int(expected.size),
        "max_absolute_difference": differences.max().to_dict(),
        "tolerance": tolerance,
        "passed": bool((differences <= tolerance).all().all()),
        "source": "Original R default, native probabilities and sample(), seed 1234.",
        "python_input": "Original PSA coefficients and RNG state. Outcomes and survey estimates computed in Python."
    }
    (output / "default_parity.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report["passed"]:
        raise AssertionError(f"R/Python discrepancy: {report['max_absolute_difference']}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", help="Folder with original DOC-M inputs and the private engine")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "docm")
    parser.add_argument("--reference", type=Path, help="Folder containing r_parameters.npz and r_default.csv")
    parser.add_argument("--rscript", help="Optionally regenerate the reference in R before comparing")
    args = parser.parse_args()
    workspace = locate_workspace(args.workspace)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.rscript:
        generate_fixture(args.rscript, workspace, args.output)
    reference = args.output
    if not args.rscript:
        if args.reference is not None:
            reference = args.reference
        elif not (reference / "r_parameters.npz").exists():
            reference = Path(__file__).resolve().parents[1] / "results" / "docm"
    print(json.dumps(paired_replay(workspace, args.output, fixture=reference), indent=2))
