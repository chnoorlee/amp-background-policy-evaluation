"""Package sealed September extension evidence for local review and metric replay."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import io
import json
import os
import platform
import stat
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import bib_package as baseline


ROOT = Path(__file__).resolve().parents[1]
REVISION = Path("results/bib_revision")
BACKGROUND = REVISION / "background_robustness_20260914"
ESM = REVISION / "background_esm_20260914_run2"
ASSAY = REVISION / "assay_transfer_20260914"
TRANSFER = REVISION / "background_assay_transfer_20260914"
REPORT = REVISION / "extension_report_20260914"
CURATION = Path("data/bib_revision/external_extension_20260914")
GENERATED = Path("paper/bib_revision/generated_extension")
DEFAULT_ARCHIVE = Path("dist/bib_revision_review_20260914.zip")
RESERVED = {"PACKAGE_MANIFEST.json", "REPRODUCIBILITY_SCOPE.txt", "OMITTED_INPUT_INVENTORY.json", "ENVIRONMENT_VERSIONS.json"}
MAX_FILE = 128 * 1024 ** 2
MAX_TOTAL = 500 * 1024 ** 2
SCOPE = """LOCAL REVIEW PACKAGE, NOT A PUBLIC DATA RELEASE.
Files are retained byte-for-byte, including curated peptide sequences, assay
measurements, prediction scores, cohort membership and analysis exclusions.
The inherited September 9 archive remains a separate historical artifact.
This package supports reanalysis of saved predictions. It does not establish
fresh training, independent reproduction, publication readiness or acceptance.
Raw journal supplements, historical FASTA snapshots, pretrained weights,
embedding matrices, fitted models, local environments and raw search intermediates
are omitted; their bound hashes are recorded in OMITTED_INPUT_INVENTORY.json.
Exact external inputs and matching software are needed for fresh model fitting.
Historical data-release metadata and the original inherited ESM cache provenance
remain incomplete. Existing source URLs do not establish redistribution rights.
Curated sequences are retained for LOCAL review only; public release requires a
separate source-license assessment and author decisions. No public deposit,
author consent, journal acceptance or independent peer review is asserted.
See docs/bib_revision/EXTENSION_REPRODUCIBILITY.md for replay and limitations.
"""


def checked(root: Path, relative: str) -> Path:
    name = baseline.safe_member(relative)
    return baseline.safe_source(root, root / name)[0]


def merge_hashes(target: dict[str, str], root: Path, directory: Path, values: dict) -> None:
    for relative, expected in values.items():
        relative = relative.replace("\\", "/")
        path = checked(root, (directory / baseline.safe_member(relative)).as_posix())
        name = path.relative_to(root).as_posix()
        if name in target and target[name] != expected:
            raise ValueError(f"Conflicting evidence hashes: {name}")
        if baseline.sha256(path) != expected:
            raise ValueError(f"Evidence input changed: {name}")
        target[name] = expected


def evidence_inputs(root: Path) -> dict[str, str]:
    """Resolve declared inputs only; do not traverse transient tool directories."""
    inputs: dict[str, str] = {}
    for relative in (REVISION / "prepared", REVISION / "external"):
        manifest = baseline.read_json(root / relative / "manifest.json")
        merge_hashes(inputs, root, Path(), manifest.get("input_sha256", manifest.get("source_sha256", {})))
        merge_hashes(inputs, root, relative, manifest["prepared_sha256"])
    for directory in (ASSAY, TRANSFER):
        merge_hashes(inputs, root, Path(), baseline.read_json(root / directory / "provenance.json")["files"])
        for stage in ("prepare", "align", "predict", "evaluate"):
            merge_hashes(inputs, root, directory, baseline.read_json(root / directory / f"{stage}.json")["files"])
    merge_hashes(inputs, root, Path(), baseline.read_json(root / BACKGROUND / "protocol.json")["input_sha256"])
    for directory, names in (
        (BACKGROUND, ("prepared.json", "alignment_preflight.json", "training_completion.json")),
        (ESM, ("features_receipt.json", "training_completion.json")),
    ):
        for name in names:
            merge_hashes(inputs, root, directory, baseline.read_json(root / directory / name)["output_sha256"])
    return dict(sorted(inputs.items()))


def report_inputs(root: Path) -> dict[str, str]:
    sealed: dict[str, str] = {}
    for directory, generated in ((REVISION / "report", Path("paper/bib_revision/generated")), (REPORT, GENERATED)):
        trace_path = root / directory / "traceability.json"
        trace = baseline.read_json(trace_path)
        sealed[(directory / "traceability.json").as_posix()] = baseline.sha256(trace_path)
        merge_hashes(sealed, root, Path(), trace["source_files"])
        merge_hashes(sealed, root, generated, trace["generated_sha256"])
        if directory == REPORT:
            merge_hashes(sealed, root, directory, trace["report_sha256"])
    sensitivity = REVISION / "sensitivity/report/traceability.json"
    trace = baseline.read_json(root / sensitivity)
    run = REVISION / "sensitivity/runs" / baseline.safe_member(trace["run_id"])
    merge_hashes(sealed, root, run, {"completion.json": trace["completion_sha256"]})
    merge_hashes(sealed, root, run, baseline.read_json(root / run / "completion.json")["output_sha256"])
    merge_hashes(sealed, root, Path("paper/bib_revision/generated_sensitivity"), trace["generated_sha256"])
    sealed[sensitivity.as_posix()] = baseline.sha256(root / sensitivity)
    return sealed


def verify_evidence(root: Path) -> dict:
    internal_id, external_id = baseline.resolve_run_ids(root, None, None)
    problems = baseline.readiness(root, internal_id, external_id)
    if problems:
        raise ValueError("Baseline evidence is not ready: " + "; ".join(problems))
    background = importlib.import_module("bib_background_robustness")
    esm = importlib.import_module("bib_background_esm")
    assay = importlib.import_module("bib_assay_transfer")
    transfer = importlib.import_module("bib_background_assay_transfer")
    reporter = importlib.import_module("bib_extension_reporting")
    background_result = background.verified_training(root, root / BACKGROUND)
    esm_result = esm.verify_training(root, root / BACKGROUND, root / ESM)
    assay_result = assay.verify(root, root / ASSAY)
    transfer_result = transfer.verify(root, root / TRANSFER)
    if (background_result["n_models"], esm_result["n_models"], assay_result["frozen_models"], transfer_result["frozen_models"]) != (80, 40, 20, 120):
        raise ValueError("Extension model inventories differ from the prescribed 80/40/20/120")
    reporter.verify_report(root)
    trace = baseline.read_json(root / REPORT / "traceability.json")
    for directory, key in ((Path(), "source_files"), (GENERATED, "generated_sha256"), (REPORT, "report_sha256")):
        if not trace.get(key):
            raise ValueError(f"Extension reporting traceability lacks {key}")
        merge_hashes({}, root, directory, trace[key])
    return {"internal_run": internal_id, "external_run": external_id,
            "background_models": 80, "esm_models": 40, "original_transfer_models": 20,
            "repeated_transfer_models": 120, "extension_traceability_sha256": baseline.sha256(root / REPORT / "traceability.json")}


def include_extension_file(relative: str) -> bool:
    path = Path(relative)
    if not any(path.is_relative_to(directory) for directory in (BACKGROUND, ESM, ASSAY, TRANSFER, REPORT)):
        return False
    if "alignments" in path.parts and path.name in {"raw_alignments.tsv", "search.log"}:
        return False
    return path.suffix.lower() in {".csv", ".json", ".tsv", ".tex", ".pdf", ".png", ".svg", ".fasta"}


def collect_files(root: Path, internal_id: str, external_id: str, inputs: dict[str, str]) -> list[Path]:
    selected = set(baseline.collect_files(root, internal_id, external_id))
    selected.update(root / name for name in inputs if include_extension_file(name))
    for directory in (BACKGROUND, ESM, ASSAY, TRANSFER, REPORT):
        selected.update((root / directory).glob("*.json"))
        selected.update((root / directory).glob("*.csv"))
    for extension in ("*.csv", "*.json", "*.py", "*.md"):
        selected.update((root / CURATION).glob(extension))
    trace = baseline.read_json(root / REPORT / "traceability.json")
    selected.update(root / REPORT / baseline.safe_member(name) for name in trace["report_sha256"])
    selected.update(root / GENERATED / baseline.safe_member(name) for name in trace["generated_sha256"])
    return sorted(selected)


def omission_reason(relative: str) -> str:
    path = Path(relative)
    if path.suffix.lower() in {".npz", ".npy"}:
        return "Feature or embedding matrix; required for fresh fitting/inference, not saved-prediction replay."
    if path.suffix.lower() in {".joblib", ".safetensors", ".pt", ".bin"}:
        return "Model or weight artifact; omitted from this bounded local review archive."
    if "raw" in path.parts or path.suffix.lower() in {".zip", ".xlsx", ".xls", ".pdf", ".xml", ".html"}:
        return "Original third-party source artifact; exact retrieval and license assessment remain necessary."
    if "alignments" in path.parts:
        return "Search intermediate; archived cohort masks and split assignments suffice for metric replay."
    if path.suffix.lower() in {".fasta", ".fa", ".faa"}:
        return "Historical sequence snapshot; the exact archived snapshot is required for fresh reconstruction."
    return "Bound upstream input or local tool excluded from the selected review evidence."


def omitted_inventory(root: Path, inputs: dict[str, str], selected: set[str]) -> dict:
    records = []
    for relative, expected in inputs.items():
        if relative in selected:
            continue
        path = checked(root, relative)
        records.append({"path": relative, "sha256": expected, "bytes": path.stat().st_size,
                        "reason": omission_reason(relative)})
    metadata_path = root / ESM / "embedding_metadata.json"
    pretrained = []
    if metadata_path.is_file():
        metadata = baseline.read_json(metadata_path)
        pretrained = [{"artifact": name, "sha256": sha, "revision": metadata["revision"],
                       "metadata_path": (ESM / "embedding_metadata.json").as_posix(),
                       "reason": "Pretrained weight file resides in the external model cache and is not included."}
                      for name, sha in metadata["weights_sha256"].items()]
    return {"scope": "Declared upstream files omitted from this local review package, not an environment lock.",
            "files": records, "fresh_training_reproducible_from_archive_alone": False,
            "pretrained_weights": pretrained,
            "additional_requirements": ["Exact pretrained model revision and weights recorded in embedding metadata",
                                        "Matching Python packages and alignment binary/runtime",
                                        "Source permissions and incomplete historical release provenance"]}


def verify_archive(path: Path, max_file: int = MAX_FILE, max_total: int = MAX_TOTAL) -> dict:
    if min(max_file, max_total) < 1:
        raise ValueError("Archive size limits must be positive")
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        names = [entry.filename for entry in entries]
        if len(names) != len(set(names)) or sum(entry.file_size for entry in entries) > max_total:
            raise ValueError("Duplicate archive members or excessive total size")
        if not RESERVED.issubset(names):
            raise ValueError("Required scope, omitted-input or environment metadata is missing")
        for entry in entries:
            baseline.safe_member(entry.filename)
            if entry.file_size > max_file or stat.S_ISLNK(entry.external_attr >> 16) or entry.is_dir():
                raise ValueError("Oversized, symbolic-link or directory archive member")
        if archive.getinfo("PACKAGE_MANIFEST.json").file_size > min(max_file, 10 * 1024 ** 2):
            raise ValueError("Oversized package manifest")
        manifest = json.loads(archive.read("PACKAGE_MANIFEST.json"))
        if manifest.get("format_version") != 2 or manifest.get("scope") != "local_review_exact_sequence_preservation":
            raise ValueError("Unrecognized extension archive format or scope")
        declared = [record["path"] for record in manifest["files"]]
        if len(declared) != len(set(declared)) or "PACKAGE_MANIFEST.json" in declared or set(names) != set(declared) | {"PACKAGE_MANIFEST.json"}:
            raise ValueError("Archive members differ from the complete manifest inventory")
        for record in manifest["files"]:
            baseline.safe_member(record["path"])
            generated = record["path"] in RESERVED
            if record["transformation"] != ("generated_metadata" if generated else "none"):
                raise ValueError("Unexpected archive content transformation")
            if generated and record["source_sha256"] is not None:
                raise ValueError("Generated archive metadata cannot claim an original source hash")
            hasher, count = hashlib.sha256(), 0
            with archive.open(record["path"]) as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    hasher.update(block)
                    count += len(block)
            if count != record["archived_bytes"] or hasher.hexdigest() != record["archived_sha256"]:
                raise ValueError(f"Archive member hash or size mismatch: {record['path']}")
            if record["transformation"] == "none" and record["source_sha256"] != record["archived_sha256"]:
                raise ValueError("A preserved source differs from its archived hash")
    return {"archive": str(path), "sha256": baseline.sha256(path), "verified_members": len(entries),
            "bytes": path.stat().st_size, "fresh_training_verified": False, "publication_readiness_claimed": False}


def build_archive(root: Path, output: Path, max_file: int = MAX_FILE, max_total: int = MAX_TOTAL) -> dict:
    root = root.resolve(strict=True)
    output = output.resolve()
    if min(max_file, max_total) < 1 or not output.is_relative_to(root) or output.suffix.lower() != ".zip":
        raise ValueError("Positive size limits and a .zip output inside the project are required")
    sidecar, temporary = output.with_suffix(".zip.sha256"), output.with_suffix(".zip.tmp")
    if any(path.exists() for path in (output, sidecar, temporary)):
        raise FileExistsError("Refusing to replace an existing archive, hash or incomplete archive")
    evidence = verify_evidence(root)
    inputs = evidence_inputs(root)
    expected_sources = inputs.copy()
    merge_hashes(expected_sources, root, Path(), report_inputs(root))
    selected = [baseline.safe_source(root, path) for path in collect_files(root, evidence["internal_run"], evidence["external_run"], inputs)]
    names = {name for _, name in selected}
    if len(names) != len(selected) or names & RESERVED:
        raise ValueError("Duplicate or reserved package source path")
    if any(path.stat().st_size > max_file for path, _ in selected) or sum(path.stat().st_size for path, _ in selected) > max_total:
        raise ValueError("Selected evidence exceeds configured archive size limits")
    versions: dict[str, str | None] = {}
    for name in baseline.PACKAGES + ("openpyxl",):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    generated = {"REPRODUCIBILITY_SCOPE.txt": SCOPE,
                 "OMITTED_INPUT_INVENTORY.json": json.dumps(omitted_inventory(root, inputs, names), indent=2) + "\n",
                 "ENVIRONMENT_VERSIONS.json": json.dumps({"python": platform.python_version(), "direct_package_versions": versions,
                                                           "note": "Observed packages only; null means unavailable, not a complete environment lock."}, indent=2) + "\n"}
    manifest: dict = {"format_version": 2, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "scope": "local_review_exact_sequence_preservation", "evidence": evidence, "files": []}
    source_hashes, total = {}, 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(temporary, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        def add(name: str, blocks, source_hash: str | None) -> None:
            nonlocal total
            count, hasher = 0, hashlib.sha256()
            with archive.open(name, "w", force_zip64=True) as handle:
                for block in blocks:
                    count += len(block)
                    total += len(block)
                    if count > max_file or total > max_total:
                        raise ValueError("Archive content exceeds configured size limits")
                    handle.write(block)
                    hasher.update(block)
            if source_hash is not None and hasher.hexdigest() != source_hash:
                raise ValueError(f"Source changed while packaging: {name}")
            manifest["files"].append({"path": name, "source_sha256": source_hash,
                                      "archived_sha256": hasher.hexdigest(), "archived_bytes": count,
                                      "transformation": "none" if source_hash else "generated_metadata"})
        for path, name in selected:
            source_hashes[name] = baseline.sha256(path)
            if name in expected_sources and source_hashes[name] != expected_sources[name]:
                raise ValueError(f"Source changed after seal verification: {name}")
            with path.open("rb") as handle:
                add(name, iter(lambda: handle.read(1024 * 1024), b""), source_hashes[name])
        for name, content in generated.items():
            add(name, [content.encode("utf-8")], None)
        encoded = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
        if len(encoded) > min(max_file, 10 * 1024 ** 2) or total + len(encoded) > max_total:
            raise ValueError("Package manifest exceeds archive size limits")
        archive.writestr("PACKAGE_MANIFEST.json", encoded)
    for name, expected in source_hashes.items():
        if baseline.sha256(checked(root, name)) != expected:
            raise ValueError(f"Source changed before archive commit: {name}")
    verify_archive(temporary, max_file, max_total)
    # Hard-link creation commits the verified bytes without replacing a destination.
    os.link(temporary, output)
    temporary.unlink()
    result = verify_archive(output, max_file, max_total)
    with sidecar.open("x", encoding="ascii") as handle:
        handle.write(f"{result['sha256']}  {output.name}\n")
    return result


def replay(root: Path) -> dict:
    """Recompute extension analyses without loading fitted models or feature caches."""
    import pandas as pd
    import bib_assay_transfer as assay
    import bib_background_assay_transfer as transfer

    measurements = assay.validate_measurements(pd.read_csv(root / ASSAY / "prepared/measurements.csv", keep_default_na=False))
    universe = pd.read_csv(root / ASSAY / "prepared/universe.csv")
    verified = []
    for directory, module, names in (
        (ASSAY, assay, ("endpoint_metrics", "paired_component_contrasts", "endpoint_membership")),
        (TRANSFER, transfer, ("endpoint_metrics", "individual_contrasts", "construction_summary", "endpoint_membership")),
    ):
        cohorts = pd.read_csv(root / directory / "alignments/cohorts.csv")
        predictions = pd.read_csv(root / directory / "predictions/probabilities.csv")
        module.validate_predictions(predictions, universe)
        tables = module.endpoint_tables(measurements, cohorts, predictions)
        if len(tables) != len(names):
            raise ValueError("Unexpected replay table inventory")
        for name, actual in zip(names, tables):
            serialized = io.StringIO()
            actual.to_csv(serialized, index=False)
            serialized.seek(0)
            actual = pd.read_csv(serialized)
            expected = pd.read_csv(root / directory / "analysis" / f"{name}.csv")
            pd.testing.assert_frame_equal(actual, expected, check_dtype=False, rtol=1e-10, atol=1e-12)
            verified.append({"path": (directory / "analysis" / f"{name}.csv").as_posix(), "rows": len(expected)})
    return {"status": "saved_prediction_replay_verified", "tables": verified, "fresh_training_performed": False,
            "source_curation_repeated": False, "alignment_repeated": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["plan", "build", "verify", "replay"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--max-file-mib", type=int, default=128)
    parser.add_argument("--max-total-mib", type=int, default=500)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    archive = args.archive if args.archive.is_absolute() else root / args.archive
    limits = args.max_file_mib * 1024 ** 2, args.max_total_mib * 1024 ** 2
    if min(limits) < 1:
        parser.error("Size limits must be positive")
    if args.command == "verify":
        result = verify_archive(archive, *limits)
    elif args.command == "build":
        result = build_archive(root, archive, *limits)
    elif args.command == "replay":
        result = replay(root)
    else:
        evidence = verify_evidence(root)
        inputs = evidence_inputs(root)
        selected = [baseline.safe_source(root, path) for path in collect_files(root, evidence["internal_run"], evidence["external_run"], inputs)]
        sizes = [path.stat().st_size for path, _ in selected]
        result = {"evidence": evidence, "selected_files": len(selected), "selected_bytes": sum(sizes),
                  "largest_bytes": max(sizes, default=0), "within_payload_size_limits": max(sizes, default=0) <= limits[0] and sum(sizes) <= limits[1],
                  "note": "Build also checks generated metadata sizes and refuses existing destinations."}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
