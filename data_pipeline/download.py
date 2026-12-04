"""Download the official NHANES files listed in source_files.csv and verify SHA-256."""
import argparse
import csv
import hashlib
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

MANIFEST = Path(__file__).with_name("source_files.csv")


def download_one(entry, destination):
    name = entry["file"]
    target = destination / (name + ".xpt")
    expected = entry["sha256"]
    if target.exists():
        with target.open("rb") as old_file:
            if hashlib.file_digest(old_file, "sha256").hexdigest() == expected:
                return name
        raise ValueError(f"{target} differs from the reference. Inspect it before retrying.")
    for attempt in range(3):
        temporary = None
        try:
            request = Request(entry["url"], headers={"User-Agent": "NHANES research data analysis"})
            digest = hashlib.sha256()
            with urlopen(request, timeout=120) as response:
                with tempfile.NamedTemporaryFile(dir=destination, delete=False) as output:
                    temporary = Path(output.name)
                    while block := response.read(1024 * 1024):
                        output.write(block)
                        digest.update(block)
            if temporary.stat().st_size != int(entry["bytes"]) or digest.hexdigest() != expected:
                raise ValueError(f"Wrong length or checksum for {name}")
            os.replace(temporary, target)
            return name
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path, help="Local private directory for XPT files")
    parser.add_argument("--manifest", type=Path, default=MANIFEST, help="Source file and checksum CSV")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.raw.mkdir(parents=True, exist_ok=True)
    with args.manifest.open(encoding="utf-8", newline="") as source:
        files = list(csv.DictReader(source))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for name in pool.map(lambda row: download_one(row, args.raw), files):
            print(f"Verified {name}", flush=True)


if __name__ == "__main__":
    main()
