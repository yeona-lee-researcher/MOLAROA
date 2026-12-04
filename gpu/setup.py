"""Set up official CUDA wheels in a dedicated local virtual environment."""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def choose_wheel(driver):
    for minimum, torch_version, build in [((12, 8), "2.8.0", "cu128"),
                                           ((12, 6), "2.8.0", "cu126"),
                                           ((11, 8), "2.7.1", "cu118")]:
        if driver >= minimum:
            return torch_version, build
    raise ValueError("The NVIDIA driver reports CUDA below 11.8. Update the laptop driver first.")


def driver_cuda():
    candidates = [shutil.which("nvidia-smi"), Path(os.environ.get("WINDIR", "C:/Windows")) / "System32/nvidia-smi.exe",
                  Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "NVIDIA Corporation/NVSMI/nvidia-smi.exe"]
    executable = next((str(p) for p in candidates if p and Path(p).is_file()), None)
    if not executable:
        raise SystemExit("nvidia-smi not found. Check Device Manager > Display adapters and install the NVIDIA driver.")
    report = subprocess.check_output([executable], text=True, errors="replace")
    match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", report)
    if not match:
        raise SystemExit("Read nvidia-smi output and check the NVIDIA driver.")
    return tuple(map(int,match.groups()))


def main():
    if sys.prefix == sys.base_prefix or sys.version_info[:2] != (3, 12):
        raise SystemExit("Use 07_SETUP_GPU.cmd to create a dedicated Python 3.12 environment.")
    pip = [sys.executable, "-m", "pip", "install"]
    check = subprocess.run([sys.executable,"-c","import torch; assert torch.cuda.is_available()"],capture_output=True)
    if check.returncode:
        version, build = choose_wheel(driver_cuda())
        print(f"Installing PyTorch {version} with {build}", flush=True)
        subprocess.run([*pip, "--index-url", f"https://download.pytorch.org/whl/{build}",
                        f"torch=={version}+{build}"], check=True)
    subprocess.run([*pip, "-r", str(HERE / "requirements.txt")], check=True)
    subprocess.run([sys.executable, str(HERE / "check_gpu.py")], check=True)


if __name__ == "__main__":
    main()
