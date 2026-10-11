"""Download and audit public retrospective assay data without fitting a model.

QMAP rows are explicitly consensus-derived exploratory endpoints. The AMP-Diffusion
panel retains the 484 MIC measurements independently reconciled with the original
published Figure 2A, not a prospective validation set generated for this project.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
QMAP_REVISION = "cf5ff24fd963f293ff4bc24e5933b411bec1bf33"
QMAP_CODE_REVISION = "ea7967441ad6ee84560b3da979e709361c873548"
ASSAY_REVISION = "1a862af9078e6b55c87d1fa576f3da81851ba94b"
QMAP_BASE = f"https://huggingface.co/datasets/anthol42/qmap_benchmark_2025/resolve/{QMAP_REVISION}"
ASSAY_BASE = f"https://raw.githubusercontent.com/szczurek-lab/ampdiffusion-starter-kit/{ASSAY_REVISION}"
QMAP_CODE_BASE = f"https://raw.githubusercontent.com/anthol42/QMAP/{QMAP_CODE_REVISION}"
CANONICAL = re.compile(r"[ACDEFGHIKLMNPQRSTVWY]{10,100}\Z")
SPECIES = ("Escherichia coli", "Staphylococcus aureus")
MIC_THRESHOLD_UM = 32.0
ORIGINAL_ASSAY_DIR = ROOT / "data/bib_revision/assay_holdouts/original_source"
# These pins bind the audited figure transcription and its original publisher assets.
ASSAY_SOURCE_HASHES = {
    "Torres2025_mmc1.pdf": "df0cd94ec9d3373920ea0788f3a6a599992e1212ec9b70a5c223fef480023484",
    "Torres2025_figure2.jpg": "d97d436a371072164e1072ffe5c6d0a2f761c0a3f1d4c3aecb853f790453db5f",
    "Torres2025_figure3.jpg": "a9e9fc0215831f1b65c6d4c61b2cd4b4da89d782308641a6381895ac36baf5e6",
    "manifest.json": "c92baa31f79034872bfdd24257a119b6a6cb4bdef18bd9b9ba6cf1e956d2ae07",
    "figure2A_mic_uM.csv": "2ba3228170313b442108489e40f2c88a951131da6339af1f2069ccb80d92a7cc",
    "original_figure2A_verified_panel.csv": "efa52e11b5c26b639ec77b2713f2490976f1a9352837f61936bb12eec41f10a6",
    "figure2A_cell_reconciliation.csv": "a18a9778799d05633973204c77f50061cfd97985f6eae94a50630da0351bf143",
    "tableS1_sequence_reconciliation.csv": "420f2b1bec7b776f2d7970ec8233934f49eb0cf6b49a294ca3941cd5f51d1c52",
    "reconciliation_summary.json": "be3ab4600ecdace25225c23c46acc932afed92aa135da41da6e7107d20056650",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def recorded_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def download(url: str, path: Path, revision: str, expected_sha256: str | None = None) -> dict:
    """Retain downloaded bytes and checksum provenance; never overwrite a cached snapshot."""
    cached = path.read_bytes() if path.exists() else None
    if cached is None or expected_sha256 is None:
        request = urllib.request.Request(url, headers={"User-Agent": "AMP-retrospective-audit/1.0"})
        with urllib.request.urlopen(request, timeout=180) as response:
            content = response.read()
        if cached is not None and cached != content:
            raise ValueError(f"Unmanifested cache differs from the pinned source: {path}")
    else:
        content = cached
    digest = hashlib.sha256(content).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"Snapshot checksum mismatch: {path}")
    if cached is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return {
        "url": url,
        "revision": revision,
        "local_path": recorded_path(path),
        "sha256": digest,
        "bytes": len(content),
        "verified_at_utc": utc_now(),
    }


def canonical_sequence(sequence: object) -> bool:
    # QMAP lower-case residues encode D stereochemistry and must not be uppercased.
    return isinstance(sequence, str) and CANONICAL.fullmatch(sequence) is not None


def classify_mic(value: float, relation: str, threshold: float = MIC_THRESHOLD_UM) -> int | None:
    """1 denotes MIC <= threshold; 0 denotes MIC > threshold; None is unresolved."""
    if not math.isfinite(value) or value <= 0 or not math.isfinite(threshold) or threshold <= 0:
        return None
    if relation == "=":
        return int(value <= threshold)
    if relation == ">":
        return 0 if value >= threshold else None
    if relation == ">=":
        return 0 if value > threshold else None
    if relation in {"<", "<="}:
        return 1 if value <= threshold else None
    return None


def write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def curate_assay_panel(records: list[dict]) -> tuple[list[dict], dict]:
    rows, excluded = [], Counter()
    pairs = set()
    for record in records:
        sequence = record.get("sequence", "")
        if not canonical_sequence(sequence):
            excluded["sequence_not_unmodified_canonical_10_100"] += 1
            continue
        if record.get("modification", "").strip():
            excluded["explicit_chemical_modification"] += 1
            continue
        if record.get("mic_unit") != "uM":
            excluded["unit_not_explicit_uM"] += 1
            continue
        try:
            value = float(record["mic"])
        except (TypeError, ValueError):
            excluded["invalid_numeric_mic"] += 1
            continue
        relation = record.get("mic_relation", "")
        label = classify_mic(value, relation)
        if label is None:
            excluded["unresolved_censoring_or_value"] += 1
            continue
        strain = record["strain"]
        key = (sequence, strain)
        if key in pairs:
            raise ValueError(f"Duplicate measured peptide/strain pair: {key}")
        pairs.add(key)
        rows.append({
            "sequence": sequence,
            "label": label,
            "endpoint": f"MIC_le_32uM::{strain}",
            "source_ids": record["peptide_id"],
            "species": " ".join(strain.split()[:2]),
            "strain": strain,
            "strain_type": record.get("strain_type", ""),
            "mic_value": value,
            "mic_relation": relation,
            "mic_unit": "uM",
            "threshold_uM": MIC_THRESHOLD_UM,
            "medium": record.get("medium", ""),
            "cfu_per_ml": record.get("cfu_per_ml", ""),
            "ph": record.get("ph", ""),
            "salt": record.get("salt", ""),
            "modification": record.get("modification", ""),
            "label_basis": "published_assay_transcription",
            "publication_doi": "10.1016/j.celbio.2025.100183",
            "publication_year": 2025,
        })
    strain_labels = defaultdict(Counter)
    for row in rows:
        strain_labels[row["strain"]][str(row["label"])] += 1
    unique_peptides = len({r["sequence"] for r in rows})
    unique_strains = len(strain_labels)
    return rows, {
        "input_rows": len(records),
        "included_rows": len(rows),
        "unique_peptides": unique_peptides,
        "unique_strains": unique_strains,
        "complete_peptide_strain_panel": len(rows) == unique_peptides * unique_strains,
        "label_counts_by_strain": dict(strain_labels),
        "mic_relation_counts": dict(Counter(r["mic_relation"] for r in rows)),
        "excluded": dict(excluded),
        "missing_assay_condition_counts": {
            key: sum(not row[key] for row in rows) for key in ("medium", "cfu_per_ml", "ph", "salt")
        },
        "limitations": [
            "Third-party challenge repository transcription; original supplemental numerical table not independently reconciled.",
            "Peptides were generated and selected by the source study; this is a selected panel, not a random discovery library.",
            "A negative label denotes MIC above 32 uM for this strain, not universal antimicrobial inactivity.",
            "Repeated strains on the same peptide are correlated and must not be treated as independent peptide replicates.",
            "Blank modification field is preserved as reported and does not independently establish terminal chemistry.",
            "Training-sequence homology removal is required before external model evaluation.",
        ],
    }


def curate_verified_assay_panel(
    records: list[dict], source_dir: Path = ORIGINAL_ASSAY_DIR,
) -> tuple[list[dict], dict]:
    """Fail closed unless the original-source reconciliation is complete and unchanged."""
    source_audit = {}
    for name, expected_digest in ASSAY_SOURCE_HASHES.items():
        path = source_dir / name
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if digest != expected_digest:
            raise ValueError(f"Original assay source checksum mismatch: {name}")
        source_audit[name] = {
            "local_path": recorded_path(path), "sha256": digest, "bytes": len(content),
        }
    summary = json.loads((source_dir / "reconciliation_summary.json").read_text(encoding="utf-8"))
    if (
        summary["original_figure2A_cells"] != 484 or summary["matching_cells"] != 484
        or summary["mismatched_cells"] or summary["sequence_matches"] != 46
    ):
        raise ValueError("Original assay reconciliation is incomplete or contains mismatches")
    verified = list(csv.DictReader(io.StringIO(
        (source_dir / "original_figure2A_verified_panel.csv").read_text(encoding="utf-8")
    )))
    expected_ids = {f"AMP_diff2-{number}" for number in range(1, 45)}
    supported = {(row["source_ids"], row["strain"]): row for row in verified}
    strains = {row["strain"] for row in verified}
    if (
        len(verified) != 484 or len(supported) != 484 or len(strains) != 11
        or set(supported) != {(peptide_id, strain) for peptide_id in expected_ids for strain in strains}
    ):
        raise ValueError("Original assay panel must contain exactly IDs 1-44 by 11 strains")
    lookup = {(row["peptide_id"], row["strain"]): row for row in records}
    full_ids = expected_ids | {"AMP_diff2-45", "AMP_diff2-46"}
    if (
        len(records) != 506 or len(lookup) != 506
        or set(lookup) != {(peptide_id, strain) for peptide_id in full_ids for strain in strains}
    ):
        raise ValueError("Expected unchanged 506-record challenge source with unique peptide/strain keys")
    verified_records = []
    for key, original in supported.items():
        record = lookup[key]
        try:
            matching = (
                record["sequence"] == original["sequence"]
                and record["mic_unit"] == original["mic_unit"] == "uM"
                and record["mic_relation"] == original["mic_relation"]
                and float(record["mic"]) == float(original["mic_value"])
                and classify_mic(float(original["mic_value"]), original["mic_relation"])
                == int(original["label"])
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid challenge/original assay record: {key}") from error
        if not matching:
            raise ValueError(f"Challenge/original assay measurement mismatch: {key}")
        # Do not promote unverified challenge conditions or chemistry into original evidence.
        verified_records.append({
            "peptide_id": original["source_ids"], "sequence": original["sequence"],
            "strain": original["strain"], "mic": original["mic_value"],
            "mic_relation": original["mic_relation"], "mic_unit": original["mic_unit"],
        })
    rows, audit = curate_assay_panel(verified_records)
    if len(rows) != 484 or audit["excluded"]:
        raise ValueError("Verified original assay rows unexpectedly failed curation")
    for row in rows:
        row.update({
            "label_basis": "original_published_assay_figure",
            "sequence_source": "Original supplementary Table S1",
            "measurement_source": "Original Figure 2A",
            "conditions_status": "Not independently verified from original figure or supplementary PDF",
        })
    audit.update({
        "input_rows": len(records),
        "excluded": {"no_original_figure2A_MIC_row": 22},
        "excluded_peptide_ids": ["AMP_diff2-45", "AMP_diff2-46"],
        "reconciliation": {
            "matching_MIC_cells": 484, "mismatched_MIC_cells": 0,
            "matching_tableS1_sequences": 46,
            "raw_challenge_sha256": summary["challenge_sha256"],
            "source_artifacts": source_audit,
        },
    })
    audit["limitations"][0] = (
        "All 484 MIC cells independently reconciled with original Figure 2A and sequences with Table S1; "
        "this is a published figure transcription, not laboratory replicate-level raw data."
    )
    audit["limitations"][4] = (
        "Medium, inoculum, pH, salt and terminal chemistry were not independently verified "
        "from retrieved original sources and are left empty."
    )
    return rows, audit


def curate_qmap(records: list[dict]) -> tuple[list[dict], list[dict], dict]:
    rows, excluded = [], Counter()
    for record in records:
        sequence = record.get("sequence")
        if not canonical_sequence(sequence):
            excluded["sequence_noncanonical_stereochemical_or_outside_10_100"] += 1
            continue
        for species in SPECIES:
            values = record.get("targets", {}).get(species)
            if values is None:
                excluded[f"no_target::{species}"] += 1
                continue
            if len(values) != 3 or not all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in values):
                excluded["invalid_consensus_values"] += 1
                continue
            low, high, mean = values
            if low > high or not low <= mean <= high:
                excluded["inconsistent_consensus_bounds"] += 1
                continue
            rows.append({
                "sequence": sequence,
                "label": int(mean <= MIC_THRESHOLD_UM),
                "endpoint": f"QMAP_consensus_MIC_le_32::{species}",
                "source_ids": str(record["id"]),
                "species": species,
                "strain": "unavailable_species_aggregated",
                "mic_min": low,
                "mic_max": high,
                "mic_mean": mean,
                "mic_unit": "uM_intended_by_upstream_not_row_auditable",
                "original_mic_relation": "unavailable_discarded_upstream",
                "threshold": MIC_THRESHOLD_UM,
                "consensus_range_crosses_threshold": int(low <= MIC_THRESHOLD_UM < high),
                "nterminal": record.get("nterminal") or "",
                "cterminal": record.get("cterminal") or "",
                "bonds": json.dumps(record.get("bonds", []), separators=(",", ":")),
                "label_basis": "exploratory_QMAP_consensus_not_assay_inactivity_ground_truth",
                "original_assay_metadata": "unavailable_in_snapshot",
                "publication_doi": "10.1038/s41598-026-56004-8",
            })
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["sequence"], row["endpoint"])].append(row)
    unique, conflicts = [], 0
    for _, group in sorted(grouped.items()):
        # Sequence-only prediction cannot distinguish chemistry or contradictory targets.
        if len({r["label"] for r in group}) != 1:
            conflicts += 1
            continue
        representative = dict(group[0])
        representative["source_ids"] = ";".join(sorted({r["source_ids"] for r in group}))
        representative["n_source_records"] = len(group)
        representative["mic_min"] = min(r["mic_min"] for r in group)
        representative["mic_max"] = max(r["mic_max"] for r in group)
        representative["mic_mean"] = sum(r["mic_mean"] for r in group) / len(group)
        representative["consensus_range_crosses_threshold"] = int(representative["mic_min"] <= MIC_THRESHOLD_UM < representative["mic_max"])
        representative["nterminal"] = json.dumps(sorted({r["nterminal"] for r in group}))
        representative["cterminal"] = json.dumps(sorted({r["cterminal"] for r in group}))
        representative["bonds"] = json.dumps(sorted({r["bonds"] for r in group}))
        unique.append(representative)
    return rows, unique, {
        "input_records": len(records),
        "included_species_records": len(rows),
        "unique_sequence_endpoints": len(unique),
        "conflicting_sequence_endpoint_groups_excluded": conflicts,
        "excluded": dict(excluded),
        "endpoint_counts": dict(Counter(r["endpoint"] for r in unique)),
        "label_counts": dict(Counter(str(r["label"]) for r in unique)),
        "limitations": [
            "Exploratory consensus transfer only; these labels must not be described as experimentally confirmed inactive controls.",
            "Upstream converts ug/ml to uM but passes other nonmissing units; row units are not retained or auditable.",
            "Upstream replaces one-sided unbounded concentrations with finite bounds; original censoring is irrecoverable.",
            "Species consensus merges strains, assay conditions and source publications; original years and PMIDs are absent.",
            "Chemical terminal modifications and bonds remain in the records; sequence-only models do not encode them.",
            "QMAP and APD3 can share sequences and close homologs; an external homology audit is required.",
            "No license declaration was present in the pinned HF card or GitHub repository metadata; do not assert redistribution permission.",
            "HC50 consensus prioritizes human then pools other mammals; no homogeneous hemolysis holdout is exported.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/bib_revision/qmap")
    parser.add_argument("--audit-path", type=Path, default=ROOT / "results/bib_revision/external_data_audit.json")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    manifest_path = out / "download_manifest.json"
    existing = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    expected = {entry["url"]: entry for entry in existing}
    sources = [
        (f"{QMAP_BASE}/dbaasp.json", "raw/dbaasp.json", QMAP_REVISION, "1f68ca0228f8deb3899af992cc8ff4729aff636e3d1af10dba19ba34227f404f"),
        (f"{QMAP_BASE}/benchmark_split_0.json", "raw/benchmark_split_0.json", QMAP_REVISION, None),
        (f"{QMAP_BASE}/README.md", "sources/qmap_dataset_README.md", QMAP_REVISION, None),
        (f"{QMAP_CODE_BASE}/data/dbaasp/build_dataset.py", "sources/qmap_build_dataset.py.txt", QMAP_CODE_REVISION, None),
        (f"{QMAP_CODE_BASE}/data/dbaasp/dbaasp/target_base.py", "sources/qmap_target_base.py.txt", QMAP_CODE_REVISION, None),
        (f"{QMAP_CODE_BASE}/data/dbaasp/dbaasp/target.py", "sources/qmap_target.py.txt", QMAP_CODE_REVISION, None),
        (f"{ASSAY_BASE}/experimental/mic.csv", "raw/ampdiffusion_mic.csv", ASSAY_REVISION, None),
        (f"{ASSAY_BASE}/experimental/README.md", "sources/ampdiffusion_experimental_README.md", ASSAY_REVISION, None),
        (f"{ASSAY_BASE}/LICENSE", "sources/ampdiffusion_LICENSE", ASSAY_REVISION, None),
    ]
    manifest = []
    for url, relative, revision, digest in sources:
        previous = expected.get(url)
        item = download(url, out / relative, revision, digest or (previous or {}).get("sha256"))
        item["first_verified_at_utc"] = previous.get("first_verified_at_utc", previous.get("verified_at_utc")) if previous else item["verified_at_utc"]
        manifest.append(item)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Verified {relative}: {item['bytes']} bytes", flush=True)
    qmap = json.loads((out / "raw/dbaasp.json").read_text(encoding="utf-8"))
    qmap_rows, qmap_unique, qmap_audit = curate_qmap(qmap)
    write_csv(out / "qmap_consensus_records.csv", qmap_rows)
    write_csv(out / "qmap_consensus_unique.csv", qmap_unique)
    assay_records = list(csv.DictReader(io.StringIO((out / "raw/ampdiffusion_mic.csv").read_text(encoding="utf-8"))))
    assay_rows, assay_audit = curate_verified_assay_panel(assay_records)
    if hashlib.sha256((out / "raw/ampdiffusion_mic.csv").read_bytes()).hexdigest() != assay_audit["reconciliation"]["raw_challenge_sha256"]:
        raise ValueError("Raw challenge snapshot differs from the original-source reconciliation")
    write_csv(out / "ampdiffusion_assay_panel.csv", assay_rows)
    audit = {
        "created_at_utc": utc_now(),
        "protocol": {
            "threshold_uM": MIC_THRESHOLD_UM,
            "threshold_selected_without_model_predictions": True,
            "canonical_length": [10, 100],
            "no_model_training_or_selection": True,
            "positive_definition": "MIC <= 32 uM for named target; does not imply clinical efficacy",
        },
        "qmap": qmap_audit,
        "ampdiffusion": assay_audit,
        "outputs": {
            "qmap_records": recorded_path(out / "qmap_consensus_records.csv"),
            "qmap_unique": recorded_path(out / "qmap_consensus_unique.csv"),
            "assay_panel": recorded_path(out / "ampdiffusion_assay_panel.csv"),
            "manifest": recorded_path(manifest_path),
        },
        "existing_local_data": {
            "ESCAPE": "Annotation-derived global AMP labels; no original MIC, strain, assay-source PMID or year columns. Not confirmed inactive controls.",
            "Hemolytik2": "Includes pmid,year,seq,chemical metadata,activity text,RBC source. Existing sequence-level any-hemolysis labels pool assay conditions.",
            "HemoPI2": "Sequence,uM,label columns only; original assay metadata missing and possible shared Hemolytik sequences.",
        },
    }
    args.audit_path.parent.mkdir(parents=True, exist_ok=True)
    args.audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"qmap": qmap_audit, "ampdiffusion": assay_audit}, indent=2))


if __name__ == "__main__":
    main()
