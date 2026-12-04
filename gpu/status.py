"""Print or export an aggregate status update for a local or packaged experiment."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_status(folder):
    progress = json.loads((folder / "progress.json").read_text(encoding="utf-8"))
    meta = {}
    if (folder / "run.json").is_file():
        meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    lines = ["# MOLAR-OA experiment status", "", f"Run: {folder.name}",
             f"Phase: {progress['phase']} | {progress['utc']}",
             f"Device: {progress['device']} | GPU: {meta.get('gpu') or 'none recorded'}",
             f"Elapsed: {progress['elapsed_seconds']} seconds"]
    for label in ["task","inputs","fold","fit","epoch","error_type","message"]:
        if label in progress:
            lines.append(f"{label}: {progress[label]}")
    for name in ["development_oof.csv","metrics.csv"]:
        if (folder / name).is_file():
            lines += ["", name]
            with (folder/name).open(encoding="utf-8",newline="") as stream:
                for row in csv.DictReader(stream):
                    identity = " / ".join(row[c] for c in ["task","inputs","model"] if row.get(c))
                    values = [f"{c} {float(row[c]):.4f}" for c in ["auroc","average_precision","mae","brier"] if row.get(c)]
                    lines.append(f"- {identity}: {', '.join(values)}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT/"runs")
    parser.add_argument("--run",type=Path,help="Choose one specific run directory.")
    parser.add_argument("--save",action="store_true",help="Also write CHAT_STATUS.md within that run.")
    args = parser.parse_args()
    if args.run:
        folder = args.run
    else:
        matches = list(args.root.glob("*/progress.json"))
        if not matches:
            raise SystemExit("No experiment run found yet. Start 08_RUN_GPU.cmd.")
        folder = max(matches,key=lambda path:path.stat().st_mtime_ns).parent
    message = read_status(folder)
    print(message)
    if args.save:
        (folder/"CHAT_STATUS.md").write_text(message,encoding="utf-8")
