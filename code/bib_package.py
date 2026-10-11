"""Build a bounded, hash-verified review archive without redistributing raw data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import io
import itertools
import json
import os
import platform
import re
import stat
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import zipfile

from bib_sensitivity_reporting import verify_report as verify_sensitivity_report


ROOT = Path(__file__).resolve().parents[1]
POLICIES = ("original_unmatched", "length_only_matched", "covariate_only_matched", "fully_matched")
SCHEMES = ("random", "sequence70", "sequence40")
MODELS = ("covariates_LR", "descriptors35_LR", "descriptors460_RF", "descriptors460_LGBM", "ESM_LR")
RECONCILIATION_FILES = ("reconcile.py", "manifest.json", "reconciliation_summary.json")
PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "threadpoolctl", "joblib", "matplotlib", "pytest", "torch", "transformers", "huggingface-hub", "safetensors", "requests", "biopython")
SCOPE = """This archive supports review and reanalysis of recorded model outputs.
It does not contain raw third-party datasets, pretrained weights, feature NPZs,
trained joblib models, local environments, tools, or original private files.
Sequence fields in CSV and JSON outputs are replaced with SHA256 identifiers. Stable
sequence IDs, labels, groups, scores and other derived fields remain available.
Source-file and archived-file hashes are recorded separately for transformed files.
Fresh model fitting requires legally obtained, hash-matching archived inputs.
The inherited internal ESM cache lacks its original immutable model revision;
APD3/UniProt snapshot release and retrieval provenance are incompletely recorded.
Public external fetchers use pinned sources, but do not grant redistribution rights.
No public repository, DOI, author approval, journal acceptance or fresh-install
reproduction is asserted by creation or verification of this local archive.
See docs/bib_revision/REPRODUCIBILITY.md for commands and limitations.
"""


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def safe_member(name: str) -> str:
    parsed = PurePosixPath(name)
    if not name or "\\" in name or parsed.is_absolute() or any(part in {".", ".."} for part in name.split("/")) or ":" in name:
        raise ValueError(f"Unsafe archive member: {name}")
    if any(not part for part in name.split("/")):
        raise ValueError(f"Empty archive path component: {name}")
    return parsed.as_posix()


def safe_source(root: Path, path: Path) -> tuple[Path, str]:
    root = root.resolve(strict=True)
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise ValueError(f"Source escapes project root: {path}")
    if path.is_symlink() or any(parent.is_symlink() for parent in path.parents if parent != root and parent.is_relative_to(root)):
        raise ValueError(f"Symbolic-link input is not permitted: {path}")
    relative = safe_member(resolved.relative_to(root).as_posix())
    if not resolved.is_file():
        raise ValueError(f"Not a file: {path}")
    return resolved, relative


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def resolve_run_ids(root: Path, internal_id: str | None, external_id: str | None) -> tuple[str, str]:
    trace_path = root / "results" / "bib_revision" / "report" / "traceability.json"
    requested = {"internal_run": internal_id, "external_run": external_id}
    if trace_path.is_file():
        traceability = read_json(trace_path)
        for key, value in requested.items():
            recorded = Path(traceability[key]).name
            if value is not None and value != recorded:
                raise ValueError(f"Requested {key} disagrees with final manuscript traceability")
            requested[key] = recorded
    if any(not value or not re.fullmatch(r"[0-9a-f]{16}", value) for value in requested.values()):
        raise ValueError("Final reporting traceability must select both run IDs; explicit IDs can be used for a pre-report plan")
    return str(requested["internal_run"]), str(requested["external_run"])


def readiness(root: Path, internal_id: str, external_id: str) -> list[str]:
    problems = []
    internal = root / "results" / "bib_revision" / "runs" / internal_id
    external = root / "results" / "bib_revision" / "external" / "runs" / external_id
    revision = root / "results" / "bib_revision"
    required = [
        root / "paper" / "bib_revision" / "main.pdf", root / "paper" / "bib_revision" / "main.tex",
        root / "paper" / "bib_revision" / "references.bib", root / "docs" / "bib_revision" / "REPRODUCIBILITY.md",
        internal / "manifest.json", internal / "seed_metrics.csv", internal / "aggregate_metrics.csv",
        internal / "fold_metrics.csv", internal / "oof_predictions.csv", internal / "preflight.json",
        external / "manifest.json", external / "completion.json", external / "endpoint_metrics.csv",
        external / "paired_bootstrap.csv", external / "cohort_membership.csv", external / "probabilities.csv",
        root / "results" / "bib_revision" / "report" / "traceability.json",
    ]
    required += [root / "code" / name for name in [
        "bib_benchmark.py", "bib_external_evaluation.py", "bib_reporting.py",
        "bib_alignments.py", "bib_external_data.py", "bib_package.py", "feature_extraction.py",
        "reproducibility_data.py", "real_data_pipeline.py",
    ]]
    required.append(root / "tests" / "test_cdhit_parser.py")
    required += [root / "docs" / "bib_revision" / name for name in [
        "analysis_protocol.md", "existing_evidence_audit.md", "reference_audit.md", "assay_reconciliation.md",
    ]]
    required += [root / "data" / "bib_revision" / "qmap" / name for name in ["download_manifest.json", "README.md"]]
    original_source = root / "data" / "bib_revision" / "assay_holdouts" / "original_source"
    required += [original_source / name for name in RECONCILIATION_FILES]
    required += [revision / name for name in [
        "prepared/manifest.json", "external/manifest.json", "external/embedding_cache_verification.json",
        "external/embedding_plan.json", "external_data_audit.json",
    ]]
    expected_splits = {f"{policy}__{scheme}__{seed}.csv" for policy, scheme, seed in itertools.product(POLICIES, SCHEMES, (42, 43, 44))}
    required += [internal / "splits" / name for name in sorted(expected_splits)]
    for path in required:
        if not path.is_file():
            problems.append(f"Missing {path.relative_to(root).as_posix()}")
    if problems:
        return problems
    if {path.name for path in (internal / "splits").glob("*.csv")} != expected_splits:
        problems.append("Split files do not exactly match the 36 prespecified policy/scheme/seed combinations")
    assay_audit = read_json(revision / "external_data_audit.json")["ampdiffusion"]
    reconciliation = read_json(original_source / "reconciliation_summary.json")
    if assay_audit.get("unique_peptides") != 44 or assay_audit.get("included_rows") != 484:
        problems.append("External audit does not describe the corrected 44-peptide, 484-cell assay panel")
    if reconciliation.get("original_figure2A_peptides") != 44 or reconciliation.get("matching_cells") != 484 or reconciliation.get("mismatched_cells") != []:
        problems.append("Original-source reconciliation is incomplete or inconsistent with the corrected assay panel")
    source_records = assay_audit.get("reconciliation", {}).get("source_artifacts", {})
    for name in ["manifest.json", "reconciliation_summary.json"]:
        if sha256(original_source / name) != source_records.get(name, {}).get("sha256"):
            problems.append(f"Original-source audit metadata changed: {name}")
    internal_manifest, external_manifest = read_json(internal / "manifest.json"), read_json(external / "manifest.json")
    for run_id, manifest in [(internal_id, internal_manifest), (external_id, external_manifest)]:
        if not manifest.get("fingerprint", "").startswith(run_id):
            problems.append(f"Run fingerprint does not match selected ID {run_id}")
    if internal_manifest.get("smoke") or internal_manifest.get("outer_folds") != 5 or internal_manifest.get("inner_folds") != 3:
        problems.append("Internal run is a smoke or nonstandard-fold run")
    code_checks = [
        ("code/bib_benchmark.py", internal_manifest.get("runner_sha256")),
        ("code/bib_benchmark.py", external_manifest.get("benchmark_runner_sha256")),
        ("code/bib_external_evaluation.py", external_manifest.get("runner_sha256")),
    ]
    for relative, expected in code_checks:
        if sha256(root / relative) != expected:
            problems.append(f"Current {relative} differs from the selected run source")
    extractor_hash = sha256(root / "code" / "feature_extraction.py")
    for prepared in [revision / "prepared" / "manifest.json", revision / "external" / "manifest.json"]:
        if read_json(prepared).get("feature_extractor_sha256") != extractor_hash:
            problems.append(f"Feature extraction code differs from the recorded preparation: {prepared.relative_to(root)}")
    input_checks = [
        (revision / "prepared" / "manifest.json", internal_manifest.get("prepared_manifest_sha256")),
        (revision / "prepared" / "manifest.json", external_manifest.get("training_manifest_sha256")),
        (revision / "external" / "manifest.json", external_manifest.get("external_manifest_sha256")),
        (revision / "alignments" / "manifest.json", internal_manifest.get("alignment_manifest_sha256")),
        (revision / "alignments" / "edges.tsv", internal_manifest.get("edges_sha256")),
        (revision / "alignments" / "manifest.json", external_manifest.get("internal_alignment_manifest_sha256")),
        (revision / "alignments" / "edges.tsv", external_manifest.get("internal_edges_sha256")),
        (revision / "external" / "alignments" / "manifest.json", external_manifest.get("external_alignment_manifest_sha256")),
        (revision / "external" / "alignments" / "edges.tsv", external_manifest.get("external_edges_sha256")),
    ]
    for path, expected_hash in input_checks:
        if not path.is_file() or sha256(path) != expected_hash:
            problems.append(f"Packaged input metadata differs from the selected run: {path.relative_to(root)}")
    traceability = read_json(revision / "report" / "traceability.json")
    for key, expected_path in [("internal_run", internal), ("external_run", external)]:
        recorded = Path(traceability[key])
        recorded = recorded if recorded.is_absolute() else root / recorded
        if recorded.resolve() != expected_path.resolve():
            problems.append(f"Manuscript reporting used a different {key}")
    if sha256(root / "code" / "bib_reporting.py") != traceability.get("reporting_source_sha256"):
        problems.append("Reporting code differs from the manuscript generation record")
    for recorded, expected_hash in traceability["source_files"].items():
        path = Path(recorded)
        path = path if path.is_absolute() else root / path
        checked, relative = safe_source(root, path)
        if sha256(checked) != expected_hash:
            problems.append(f"Manuscript reporting input changed: {relative}")
    for name, expected_hash in traceability["generated_sha256"].items():
        path = root / "paper" / "bib_revision" / "generated" / safe_member(name)
        if not path.is_file() or sha256(path) != expected_hash:
            problems.append(f"Generated manuscript artifact changed: {name}")
    seed_rows = rows(internal / "seed_metrics.csv")
    actual = {(row["policy"], row["scheme"], row["model"], int(row["seed"])) for row in seed_rows}
    expected = set(itertools.product(POLICIES, SCHEMES, MODELS, (42, 43, 44)))
    if actual != expected or len(seed_rows) != len(expected):
        problems.append("Internal summary does not contain exactly all 180 policy/scheme/model/seed combinations")
    if any(row["complete"].lower() != "true" or row["smoke"].lower() != "false" or int(row["n"]) != 3538 for row in seed_rows):
        problems.append("Internal summary contains incomplete, smoke or incorrectly sized evaluations")
    completion = read_json(external / "completion.json")
    if completion.get("models_completed") != 20 or completion.get("bootstrap_replicates") != 2000 or completion.get("protocol_deviations"):
        problems.append("External completion record is incomplete or records a nonstandard evaluation")
    internal_jobs = sorted(internal.glob("jobs/*/*/*/*/*/result.json"))
    external_jobs = sorted(external.glob("models/*/*/result.json"))
    if len(internal_jobs) != 900 or len(external_jobs) != 20:
        problems.append("Expected 900 internal fold jobs and 20 external fitted-model records")
    for path in internal_jobs + external_jobs:
        record = read_json(path)
        is_internal = path.is_relative_to(internal)
        expected_fingerprint = internal_manifest["fingerprint"] if is_internal else external_manifest["fingerprint"]
        if record.get("fingerprint") != expected_fingerprint:
            problems.append(f"Job fingerprint mismatch: {path.relative_to(root)}")
            continue
        prediction = path.with_name("predictions.csv" if is_internal else "probabilities.csv")
        hash_key = "predictions_sha256" if is_internal else "probabilities_sha256"
        if not prediction.is_file() or sha256(prediction) != record.get(hash_key):
            problems.append(f"Job prediction missing or changed: {prediction.relative_to(root)}")
    if len(rows(external / "endpoint_metrics.csv")) != 1400:
        problems.append("Expected 1400 prespecified external endpoint/filter/model/policy metric rows")
    if len(rows(external / "paired_bootstrap.csv")) != 40:
        problems.append("Expected 40 primary endpoint/filter/model/metric paired contrasts")
    try:
        verify_sensitivity_report(root)
    except (OSError, ValueError, KeyError) as error:
        problems.append(f"Sensitivity evidence is not ready: {error}")
    return problems


def collect_files(root: Path, internal_id: str, external_id: str) -> list[Path]:
    files = set()
    manuscript = root / "paper" / "bib_revision"
    for extension in ("*.tex", "*.bib", "*.pdf", "*.png", "*.jpg", "*.jpeg", "*.svg"):
        files.update(manuscript.rglob(extension))
    files.update((root / "code").glob("bib_*.py"))
    files.add(root / "code" / "feature_extraction.py")
    files.update(root / "code" / name for name in ("reproducibility_data.py", "real_data_pipeline.py"))
    files.update((root / "tests").glob("test_bib_*.py"))
    files.add(root / "tests" / "test_cdhit_parser.py")
    files.update((root / "docs" / "bib_revision").glob("*.md"))
    revision = root / "results" / "bib_revision"
    for relative in ("prepared/manifest.json", "external/manifest.json", "external/embedding_cache_verification.json", "external/embedding_plan.json", "alignments/manifest.json", "alignments/edges.tsv", "external/alignments/manifest.json", "external/alignments/edges.tsv", "external_data_audit.json"):
        files.add(revision / relative)
    for directory in (revision / "report", revision / "reporting", revision / "figures"):
        for extension in ("*.json", "*.csv", "*.tex", "*.pdf", "*.png", "*.svg"):
            files.update(directory.rglob(extension))
    internal = revision / "runs" / internal_id
    external = revision / "external" / "runs" / external_id
    for extension in ("*.json", "*.csv"):
        files.update(internal.glob(extension))
        files.update(external.glob(extension))
    files.update((internal / "splits").glob("*.csv"))
    files.update(internal.glob("jobs/*/*/*/*/*/result.json"))
    files.update(external.glob("models/*/*/result.json"))
    files.add(root / "data" / "bib_revision" / "qmap" / "download_manifest.json")
    files.add(root / "data" / "bib_revision" / "qmap" / "README.md")
    files.update(root / "data" / "bib_revision" / "assay_holdouts" / "original_source" / name for name in RECONCILIATION_FILES)
    files.update(root / "data/bib_revision/omegamp" / name for name in
                 ("source_manifest.json", "assay_metadata.json", "README.md"))
    sensitivity_trace = revision / "sensitivity/report/traceability.json"
    if sensitivity_trace.is_file():
        sensitivity_id = read_json(sensitivity_trace).get("run_id", "")
        if not re.fullmatch(r"[0-9a-f]{16}", sensitivity_id):
            raise ValueError("Invalid sensitivity run selected for archive")
        files.add(sensitivity_trace)
        for extension in ("*.json", "*.csv"):
            files.update((revision / "sensitivity/runs" / sensitivity_id).rglob(extension))
    return sorted(path for path in files if path.is_file())


def csv_payload(path: Path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames
        if not columns:
            raise ValueError(f"CSV has no header: {path}")
        sequence_columns = [column for column in columns if column.lower() in {"sequence", "seq"}]
        renamed = [f"{column}_sha256" if column in sequence_columns else column for column in columns]
        if len(set(renamed)) != len(renamed):
            raise ValueError(f"Sequence hashing would collide with an existing CSV column: {path}")
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(renamed)
        yield buffer.getvalue().encode("utf-8")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed CSV row: {path}")
            values = [hashlib.sha256(row[column].encode("ascii")).hexdigest() if column in sequence_columns else row[column] for column in columns]
            buffer.seek(0)
            buffer.truncate(0)
            writer.writerow(values)
            yield buffer.getvalue().encode("utf-8")


def redact_json_sequences(value):
    if isinstance(value, list):
        return [redact_json_sequences(item) for item in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        if key.lower() in {"sequence", "seq", "sequences"}:
            renamed = key + "_sha256"
            if renamed in value:
                raise ValueError(f"Sequence hashing would collide with JSON field: {renamed}")
            if isinstance(item, str):
                result[renamed] = hashlib.sha256(item.encode("ascii")).hexdigest()
            elif isinstance(item, list) and all(isinstance(sequence, str) for sequence in item):
                result[renamed] = [hashlib.sha256(sequence.encode("ascii")).hexdigest() for sequence in item]
            else:
                raise ValueError(f"Unsupported sequence JSON field: {key}")
        else:
            result[key] = redact_json_sequences(item)
    return result


def input_inventory(root: Path) -> dict:
    internal = read_json(root / "results" / "bib_revision" / "prepared" / "manifest.json")
    external = read_json(root / "results" / "bib_revision" / "external" / "manifest.json")
    return {
        "training_input_sha256": internal["input_sha256"], "external_curated_source_sha256": external["source_sha256"],
        "withheld_prepared_training_sha256": internal["prepared_sha256"],
        "withheld_prepared_external_sha256": external["prepared_sha256"],
        "reason": "Raw sequences, derived feature matrices and pretrained checkpoints are not redistributed in this review archive; see guide for source and permission constraints.",
    }


def verify_archive(path: Path, max_total: int) -> dict:
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        names = [entry.filename for entry in entries]
        if len(names) != len(set(names)) or sum(entry.file_size for entry in entries) > max_total:
            raise ValueError("Duplicate members or excessive uncompressed archive size")
        for entry in entries:
            safe_member(entry.filename)
            if stat.S_ISLNK(entry.external_attr >> 16):
                raise ValueError("Symbolic links are not permitted in review archives")
        if archive.getinfo("PACKAGE_MANIFEST.json").file_size > 10 * 1024 * 1024:
            raise ValueError("Archive manifest exceeds the allowed size")
        manifest = json.loads(archive.read("PACKAGE_MANIFEST.json"))
        declared_names = [entry["path"] for entry in manifest["files"]]
        if len(declared_names) != len(set(declared_names)) or "PACKAGE_MANIFEST.json" in declared_names:
            raise ValueError("Duplicate or self-referencing archive manifest entries")
        expected_names = set(declared_names) | {"PACKAGE_MANIFEST.json"}
        if set(names) != expected_names:
            raise ValueError("Archive members do not exactly match the manifest")
        for entry in manifest["files"]:
            hasher = hashlib.sha256()
            count = 0
            with archive.open(entry["path"]) as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    hasher.update(block)
                    count += len(block)
            if count != entry["archived_bytes"] or hasher.hexdigest() != entry["archived_sha256"]:
                raise ValueError(f"Archive content failed verification: {entry['path']}")
    return {"archive": str(path), "sha256": sha256(path), "verified_members": len(entries), "bytes": path.stat().st_size}


def build_archive(root: Path, internal_id: str, external_id: str, output: Path, max_file: int, max_total: int) -> dict:
    problems = readiness(root, internal_id, external_id)
    if problems:
        raise ValueError("Archive is not ready:\n" + "\n".join(problems))
    output = output.resolve()
    if not output.is_relative_to(root.resolve()) or output.suffix.lower() != ".zip":
        raise ValueError("Output must be a .zip inside the project root")
    if output.exists():
        raise FileExistsError(f"Refusing to replace existing archive: {output}")
    sidecar = output.with_suffix(".zip.sha256")
    if sidecar.exists():
        raise FileExistsError(f"Refusing to replace existing archive hash: {sidecar}")
    selected = [safe_source(root, path) for path in collect_files(root, internal_id, external_id)]
    if any(path.stat().st_size > max_file for path, _ in selected) or sum(path.stat().st_size for path, _ in selected) > max_total:
        raise ValueError("Selected files exceed the configured size limits")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".zip.tmp")
    if temporary.exists():
        raise FileExistsError(f"Previous incomplete archive exists: {temporary}")
    sensitivity_id = read_json(root / "results/bib_revision/sensitivity/report/traceability.json")["run_id"]
    manifest = {"format_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(), "internal_run": internal_id, "external_run": external_id, "sensitivity_run": sensitivity_id, "scope": "review_output_reanalysis_with_raw_sequences_withheld", "files": []}
    total_written = 0
    with zipfile.ZipFile(temporary, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        def add(name: str, blocks, source_hash: str | None, transformation: str) -> None:
            nonlocal total_written
            safe_member(name)
            hasher = hashlib.sha256()
            count = 0
            with archive.open(name, "w", force_zip64=True) as handle:
                for block in blocks:
                    count += len(block)
                    total_written += len(block)
                    if count > max_file or total_written > max_total:
                        raise ValueError("Generated archive content exceeds configured size limits")
                    hasher.update(block)
                    handle.write(block)
            manifest["files"].append({"path": name, "source_sha256": source_hash, "archived_sha256": hasher.hexdigest(), "archived_bytes": count, "transformation": transformation})
        for path, relative in selected:
            source_hash = sha256(path)
            if path.suffix.lower() == ".csv":
                add(relative, csv_payload(path), source_hash, "CSV normalized to UTF-8 LF; sequence/seq columns replaced by SHA256")
            elif path.suffix.lower() == ".json":
                original = read_json(path)
                redacted = redact_json_sequences(original)
                if redacted != original:
                    add(relative, [(json.dumps(redacted, indent=2) + "\n").encode("utf-8")], source_hash, "JSON sequence/seq/sequences fields replaced by SHA256")
                else:
                    with path.open("rb") as handle:
                        add(relative, iter(lambda: handle.read(1024 * 1024), b""), source_hash, "none")
            else:
                with path.open("rb") as handle:
                    add(relative, iter(lambda: handle.read(1024 * 1024), b""), source_hash, "none")
            if sha256(path) != source_hash:
                raise ValueError(f"Source changed while packaging: {relative}")
        generated = {
            "REPRODUCIBILITY_SCOPE.txt": SCOPE,
            "INPUT_INVENTORY.json": json.dumps(input_inventory(root), indent=2) + "\n",
            "ENVIRONMENT_VERSIONS.json": json.dumps({"python": platform.python_version(), "direct_package_versions": {name: importlib.metadata.version(name) for name in PACKAGES}, "note": "Observed direct packages, not a complete transitive environment lock."}, indent=2) + "\n",
        }
        for name, text in generated.items():
            add(name, [text.encode("utf-8")], None, "generated_metadata")
        archive.writestr("PACKAGE_MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
    verify_archive(temporary, max_total)
    # A hard link commits the finished file atomically and refuses an existing destination.
    os.link(temporary, output)
    temporary.unlink()
    result = verify_archive(output, max_total)
    with sidecar.open("x", encoding="ascii") as handle:
        handle.write(f"{result['sha256']}  {output.name}\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["plan", "build", "verify"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--internal-run", help="Optional assertion against final manuscript traceability")
    parser.add_argument("--external-run", help="Optional assertion against final manuscript traceability")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--max-file-mib", type=int, default=256)
    parser.add_argument("--max-total-mib", type=int, default=1024)
    args = parser.parse_args()
    if min(args.max_file_mib, args.max_total_mib) < 1:
        parser.error("Size limits must be positive")
    if args.command in {"build", "verify"} and args.archive is None:
        parser.error("--archive is required")
    root = args.root.resolve(strict=True)
    if args.command != "verify":
        try:
            args.internal_run, args.external_run = resolve_run_ids(root, args.internal_run, args.external_run)
        except ValueError as error:
            parser.error(str(error))
    if args.command == "plan":
        problems = readiness(root, args.internal_run, args.external_run)
        selected = [safe_source(root, path) for path in collect_files(root, args.internal_run, args.external_run)]
        print(json.dumps({"internal_run": args.internal_run, "external_run": args.external_run, "ready": not problems, "blockers": problems, "selected_files": len(selected), "selected_source_bytes": sum(path.stat().st_size for path, _ in selected)}, indent=2))
    elif args.command == "build":
        archive = args.archive if args.archive.is_absolute() else root / args.archive
        print(json.dumps(build_archive(root, args.internal_run, args.external_run, archive, args.max_file_mib * 1024 ** 2, args.max_total_mib * 1024 ** 2), indent=2))
    else:
        print(json.dumps(verify_archive(args.archive, args.max_total_mib * 1024 ** 2), indent=2))


if __name__ == "__main__":
    main()
