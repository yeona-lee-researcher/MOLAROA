"""Verify that a real TabM backward pass changes weights on the selected CUDA device."""
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check nvidia-smi, the driver, and .venv-gpu's CUDA PyTorch build.")
    from model.tabm_candidates import build_network
    rules = {"numeric": {"test_value": {"median": 0, "bins": [-1, 0, 1]}}, "categorical": {}}
    torch.manual_seed(771)
    model = build_network(rules, "severe", "cuda")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    inputs = torch.tensor([[0.1], [0.7], [0.2], [-0.5]], device="cuda")
    flags = torch.zeros((4, 1), dtype=torch.long, device="cuda")
    parameters = [p for p in model.parameters() if p.requires_grad]
    before = [p.detach().clone() for p in parameters]
    output = model(inputs, flags)
    loss = torch.nn.functional.softplus(-output).mean()
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()
    delta = max((p.detach()-old).abs().max().item() for p,old in zip(parameters,before))
    if not output.is_cuda or not torch.isfinite(loss).item() or not delta > 0:
        raise SystemExit("The CUDA training-step check failed.")
    info = dict(python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                loss=float(loss.detach()), max_parameter_update=delta, cuda_backward=True)
    folder = ROOT / "runs"
    folder.mkdir(exist_ok=True)
    path = folder / "gpu_environment.json"
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
