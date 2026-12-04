"""Start or resume neural research and keep Windows awake only while this process runs."""
import argparse
import contextlib
import ctypes
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from gpu.research import single_worker


class ConsoleLog:
    def __init__(self,terminal,log):
        self.terminal=terminal
        self.log=log

    def write(self,text):
        self.log.write(text)
        return self.terminal.write(text)

    def flush(self):
        self.log.flush()
        self.terminal.flush()


@contextlib.contextmanager
def keep_awake():
    if os.name!="nt":
        yield
        return
    api=ctypes.windll.kernel32.SetThreadExecutionState
    # ES_CONTINUOUS | ES_SYSTEM_REQUIRED. The display may still turn off.
    if not api(0x80000001):
        print("Windows did not grant the temporary stay-awake request.",flush=True)
    try:
        yield
    finally:
        api(0x80000000)


def main():
    import torch
    from threadpoolctl import threadpool_limits
    from gpu.neural.study import TRACKS,run,status,state_id
    from gpu.tabm_followup import run as follow
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--output",type=Path,default=ROOT/"runs/neural")
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    args.tracks=TRACKS
    args.seeds=[771,772,773]
    args.arms=None
    with (single_worker(args.output/"worker.lock"),keep_awake(),threadpool_limits(limits=2),
          (args.output/"epochs.log").open("a",encoding="utf-8") as log,
          contextlib.redirect_stdout(ConsoleLog(sys.stdout,log))):
        try:
            if args.device=="cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable. Run 07_SETUP_GPU.cmd to inspect the driver and environment.")
            key,env=state_id(args.device)
            print(f"Device: {env['device']} | GPU: {env['gpu']} | results: {args.output/key}",flush=True)
            run(args)
            out=follow(args.output/key,args.output,args.device)
            from gpu.tabm_next import run as next_neural
            more=next_neural(args.output/key,args.output,args.device)
            import pandas as pd
            gates=pd.read_csv(args.output/key/"candidate_gates.csv")
            counts=gates.groupby("track").development_gate.sum().to_dict()
            additional=int(pd.read_csv(more/"results.csv").groupby("candidate").development_gate.first().sum())
            status(args.output,"Neural studies, feature-block comparisons and follow-up fits complete.\n\n"
                   +f"Development gates passed by track: {counts}\n\n{key}/scores.csv\n\n{key}/paired_effects.csv\n\n"
                   +f"Follow-up candidates passing: {additional} · {more.relative_to(args.output)}/results.csv\n\n"
                   +f"{out.relative_to(args.output)}/data_ablation.csv\n\nSee 12_TABM_CODEX.md for interpretation and the next study.")
        except (Exception,KeyboardInterrupt) as error:
            status(args.output,f"Stopped: {type(error).__name__}: {error}. Run 13_RUN_NEURAL.cmd to resume.")
            raise


if __name__=="__main__":
    main()
