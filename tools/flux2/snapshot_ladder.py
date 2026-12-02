#!/usr/bin/env python3
"""Save a complete Python ladder execution snapshot without running GPU work."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    ledger = json.loads((root / "docs/gfx1250-mm-ladder/ledger.json").read_text())
    def git(*command):
        return subprocess.check_output(["git", "-C", str(root), *command], text=True).strip()
    paths = [Path("third_party/tlx/ops/_catalog.py"), Path("python/test/unit/tlx_ops/mm_test_utils.py"),
             Path("python/test/unit/tlx_ops/test_mm_gfx1250.py")]
    paths += [p.relative_to(root) for p in (root / "third_party/tlx/ops/kernels/mm").glob("gfx1250*.py")]
    paths += [p.relative_to(root) for p in (root / "tools/flux2").iterdir() if p.suffix in (".py", ".sh", ".json")]
    args.output.mkdir(parents=True, exist_ok=True)
    archive = args.output / "ladder-source.tar.gz"
    manifest = args.output / "ladder-manifest.json"
    if archive.exists() or manifest.exists():
        raise FileExistsError("Choose a new snapshot directory; existing evidence is never overwritten")
    hashes = {str(p): hashlib.sha256((root / p).read_bytes()).hexdigest() for p in sorted(paths)}
    with tarfile.open(archive, "w:gz") as tar:
        for p in sorted(paths):
            tar.add(root / p, arcname=str(p))
    result = dict(stage=args.stage, branch=git("branch", "--show-current"),
                  source_commits=dict(upstream=ledger["upstream_commit"], compiler=ledger["upstream_commit"],
                                      fetched_upstream=git("rev-parse", "upstream/main"),
                                      aiter=ledger["aiter_commit"], branch_parent=git("rev-parse", "HEAD")),
                  files=hashes, archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
    manifest.write_text(json.dumps(result, indent=2) + "\n")
    print(manifest)


if __name__ == "__main__":
    main()
