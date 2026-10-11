"""Traceable all-pairs sequence search for the BiB revision."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def linux_path(path: Path) -> str:
    value = path.resolve().as_posix()
    if os.name == "nt":
        return "/mnt/" + value[0].lower() + value[2:]
    return value


def search(query: Path, target: Path, output: Path, threads: int = 4) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    binary = ROOT / ".tools/linux/mmseqs2/usr/bin/mmseqs-avx2"
    library = ROOT / ".tools/linux/mmseqs2/usr/lib/x86_64-linux-gnu"
    prefix = (["wsl", "-d", "Ubuntu", "--", "env",
               f"LD_LIBRARY_PATH={linux_path(library)}", linux_path(binary)]
              if os.name == "nt" else [str(binary)])
    version = subprocess.run(prefix + ["version"], check=True,
                             capture_output=True, text=True).stdout.strip()
    raw = output / "raw_alignments.tsv"
    args = ["easy-search", linux_path(query), linux_path(target), linux_path(raw),
            linux_path(output / "tmp"), "--prefilter-mode", "2",
            "--alignment-mode", "3", "-a", "1", "--min-seq-id", "0.4", "-c", "0.8",
            "--cov-mode", "0", "--seq-id-mode", "0", "-e", "1000000",
            "--max-seqs", "100000", "--mask", "0", "--comp-bias-corr", "0",
            "--threads", str(threads), "--format-output",
            "query,target,nident,alnlen,qstart,qend,qlen,tstart,tend,tlen,fident,qcov,tcov"]
    manifest = {"query_sha256": sha256(query), "target_sha256": sha256(target),
                "binary_sha256": sha256(binary), "version": version,
                "command": prefix + args, "status": "running"}
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    start = time.monotonic()
    with (output / "search.log").open("w", encoding="utf-8") as log:
        subprocess.run(prefix + args, check=True, stdout=log, stderr=subprocess.STDOUT)
    names = ["query", "target", "nident", "alnlen", "qstart", "qend", "qlen",
             "tstart", "tend", "tlen", "reported_identity", "reported_qcov", "reported_tcov"]
    frame = pd.read_csv(raw, sep="\t", header=None, names=names)
    self_hits = frame.loc[frame["query"] == frame["target"]]
    if len(self_hits) and not (self_hits.nident == self_hits.qlen).all():
        raise ValueError("Self-alignment identity is invalid; MMseqs backtrace must be enabled")
    valid = ((frame.alnlen > 0) & (frame.nident > 0) & (frame.nident <= frame.alnlen)
             & (frame.qstart >= 1) & (frame.qend >= frame.qstart) & (frame.qend <= frame.qlen)
             & (frame.tstart >= 1) & (frame.tend >= frame.tstart) & (frame.tend <= frame.tlen))
    manifest["invalid_alignment_rows_excluded"] = int((~valid).sum())
    frame = frame.loc[valid].copy()
    if manifest["query_sha256"] == manifest["target_sha256"]:
        expected_ids = {line[1:].strip().split()[0] for line in query.read_text(encoding="ascii").splitlines()
                        if line.startswith(">")}
        if set(self_hits["query"]) != expected_ids:
            raise ValueError("All-pairs search is missing expected self alignments")
    frame["fident"] = frame.nident / frame.alnlen
    frame["qcov"] = (frame.qend - frame.qstart + 1) / frame.qlen
    frame["tcov"] = (frame.tend - frame.tstart + 1) / frame.tlen
    frame = frame.loc[(frame.fident >= 0.4) & (frame.qcov >= 0.8) & (frame.tcov >= 0.8)]
    edges = output / "edges.tsv"
    frame[["query", "target", "fident", "alnlen", "qcov", "tcov"]].to_csv(
        edges, sep="\t", header=False, index=False)
    manifest.update(status="complete", seconds=time.monotonic() - start,
                    edge_rows=len(frame), raw_sha256=sha256(raw), edges_sha256=sha256(edges))
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(search(args.query, args.target, args.output, args.threads), indent=2))


if __name__ == "__main__":
    main()
