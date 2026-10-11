"""Post hoc frozen-component deletion diagnostics; never retrains or ensembles."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
from importlib.metadata import version as package_version
from io import StringIO
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("results/bib_revision/endpoint_influence_20261011")
TRANSFER = Path("results/bib_revision/background_assay_transfer_20260914")
MEASUREMENTS = Path("results/bib_revision/assay_transfer_20260914/prepared/measurements.csv")
KEYS = ["study_id", "assay_id", "species", "strain"]
SEEDS = tuple(range(1042, 1052))
POLICIES = ("original_unmatched", "fully_matched")
PRIMARY_SPECIES = {"Escherichia coli", "Staphylococcus aureus"}
FIXED_INPUTS = [
    TRANSFER / "analysis/endpoint_membership.csv",
    TRANSFER / "analysis/construction_summary.csv",
    TRANSFER / "predictions/probabilities.csv",
    MEASUREMENTS,
    Path("data/bib_revision/assay_holdouts/original_source/figure2A_cell_reconciliation.csv"),
    Path("data/bib_revision/assay_holdouts/original_source/tableS1_sequence_reconciliation.csv"),
    Path("data/bib_revision/assay_holdouts/original_source/Torres2025_figure2.jpg"),
    Path("data/bib_revision/assay_holdouts/original_source/Torres2025_mmc1.pdf"),
    Path("data/bib_revision/external_extension_20260914/curation_audit.json"),
    Path("data/bib_revision/external_extension_20260914/curation_manifest.json"),
    Path("data/bib_revision/external_extension_20260914/source_manifest.json"),
    Path("code/bib_endpoint_influence.py"),
    Path("tests/test_bib_endpoint_influence.py"),
    Path("docs/bib_revision/endpoint_influence_protocol_20261011.md"),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def boolean(series: pd.Series) -> pd.Series:
    """Reject missing or stringly truthy booleans instead of silently including rows."""
    values = series.map({True: True, False: False, "True": True, "False": False})
    if values.isna().any():
        raise ValueError("Boolean membership values must be explicitly True or False")
    return values.astype(bool)


def paired_effect(labels, unmatched, matched, ids, metric):
    """Return one effect per fitted pair, retaining empty/one-class semantics."""
    labels = np.asarray(labels)
    ids = np.asarray(ids, dtype=str)
    unmatched, matched = np.asarray(unmatched, dtype=float), np.asarray(matched, dtype=float)
    if (labels.ndim != 1 or ids.shape != labels.shape or len(set(ids)) != len(ids)
            or unmatched.shape != (10, len(labels)) or matched.shape != unmatched.shape
            or not np.isin(labels, [0, 1]).all()
            or not np.isfinite(unmatched).all() or not np.isfinite(matched).all()):
        raise ValueError("Ten aligned finite model pairs, unique IDs and binary labels required")
    if metric not in {"AP", "P@10", "P@20"}:
        raise ValueError("Unsupported metric")
    reason = "empty_endpoint" if len(labels) == 0 else ""
    if metric == "AP" and len(np.unique(labels)) < 2 and not reason:
        reason = "one_class_endpoint"
    exhaustive = metric != "AP" and 0 < len(labels) <= int(metric[2:])
    if reason:
        return np.full(10, np.nan), reason, exhaustive
    if metric == "AP":
        scorer = lambda scores: average_precision_score(labels, scores)
    else:
        k = min(int(metric[2:]), len(labels))
        scorer = lambda scores: float(labels[np.lexsort((ids, -scores))[:k]].mean())
    return np.array([scorer(m) - scorer(u) for u, m in zip(unmatched, matched)]), "", exhaustive


def component_diagnostics(labels, unmatched, matched, ids, components, metric="AP"):
    """Delete frozen components together, with no relabeling or regrouping."""
    labels, components = np.asarray(labels), np.asarray(components)
    if components.shape != labels.shape or pd.isna(components).any():
        raise ValueError("Every endpoint member requires a frozen component")
    ids = np.asarray(ids)
    unmatched, matched = np.asarray(unmatched), np.asarray(matched)
    full, reason, exhaustive = paired_effect(labels, unmatched, matched, ids, metric)
    full_mean = float(full.mean()) if not reason else np.nan
    rows, pair_rows = [], []
    for component in sorted(set(components)):
        removed = components == component
        keep = ~removed
        effects, undefined, deleted_exhaustive = paired_effect(
            labels[keep], unmatched[:, keep], matched[:, keep], ids[keep], metric)
        mean = float(effects.mean()) if not undefined else np.nan
        record = {"metric": metric, "omitted_component70": component,
                  "n_removed": int(removed.sum()), "n_removed_positive": int(labels[removed].sum()),
                  "n_removed_negative": int(removed.sum() - labels[removed].sum()),
                  "n_remaining": int(keep.sum()), "n_remaining_positive": int(labels[keep].sum()),
                  "n_remaining_negative": int(keep.sum() - labels[keep].sum()),
                  "n_remaining_components": len(set(components[keep])),
                  "full_mean": full_mean, "deleted_mean": mean,
                  "change_from_full": mean - full_mean,
                  "strict_sign_flip": bool(np.isfinite(full_mean) and np.isfinite(mean) and full_mean * mean < 0),
                  "undefined_reason": undefined, "is_exhaustive": deleted_exhaustive,
                  "ranking_comparison_informative": bool(not undefined and not deleted_exhaustive
                                                         and len(np.unique(labels[keep])) == 2),
                  "n_defined_pairs": int(np.isfinite(effects).sum())}
        rows.append(record)
        pair_rows.extend({"metric": metric, "omitted_component70": component,
                          "replicate_seed": seed, "contrast": effect, "undefined_reason": undefined}
                         for seed, effect in zip(SEEDS, effects))
    valid = [r for r in rows if np.isfinite(r["deleted_mean"])]
    influential = max(valid, key=lambda r: abs(r["change_from_full"])) if valid and np.isfinite(full_mean) else None
    informative = [r for r in valid if r["ranking_comparison_informative"]]
    summary = {"metric": metric, "n": len(labels), "n_positive": int(labels.sum()),
               "n_negative": int(len(labels) - labels.sum()), "n_components": len(set(components)),
               "full_mean": full_mean, "undefined_reason": reason, "full_is_exhaustive": exhaustive,
               "n_deletions": len(rows), "n_defined_deletions": len(valid),
               "n_undefined_deletions": len(rows) - len(valid),
               "n_strict_sign_flips": sum(r["strict_sign_flip"] for r in valid),
               "n_zero_deleted_means": sum(r["deleted_mean"] == 0 for r in valid),
               "n_exhaustive_deletions": sum(r["is_exhaustive"] for r in rows),
               "n_informative_deletions": len(informative),
               "minimum_deleted_mean": min((r["deleted_mean"] for r in valid), default=np.nan),
               "maximum_deleted_mean": max((r["deleted_mean"] for r in valid), default=np.nan),
               "minimum_informative_deleted_mean": min((r["deleted_mean"] for r in informative), default=np.nan),
               "maximum_informative_deleted_mean": max((r["deleted_mean"] for r in informative), default=np.nan),
               "most_influential_component70": influential["omitted_component70"] if influential else np.nan,
               "maximum_absolute_change": abs(influential["change_from_full"]) if influential else np.nan,
               "influential_removed_positive": influential["n_removed_positive"] if influential else np.nan,
               "influential_removed_negative": influential["n_removed_negative"] if influential else np.nan,
               "influential_deleted_mean": influential["deleted_mean"] if influential else np.nan}
    return summary, rows, pair_rows


def load(root):
    members = pd.read_csv(root / FIXED_INPUTS[0])
    members = members.loc[members.threshold_uM.eq(32) & members["filter"].eq("sequence70_disjoint")].copy()
    for column in ["eligible", "included"]:
        members[column] = boolean(members[column])
    if members.duplicated(KEYS + ["measurement_id"]).any():
        raise ValueError("Duplicate measurement membership")
    measurements = pd.read_csv(root / MEASUREMENTS, keep_default_na=False)
    measurements["eligible"] = boolean(measurements.eligible)
    if measurements.measurement_id.duplicated().any() or set(members.measurement_id) != set(measurements.measurement_id):
        raise ValueError("Measurement and membership inventories differ")
    predictions = pd.read_csv(root / FIXED_INPUTS[2])
    predictions = predictions.loc[predictions.model.eq("ESM_LR") & predictions.policy.isin(POLICIES)]
    actual = set(predictions[["replicate_seed", "policy"]].itertuples(index=False, name=None))
    if actual != {(s, p) for s in SEEDS for p in POLICIES} or predictions.duplicated(["sequence_id", "replicate_seed", "policy"]).any():
        raise ValueError("Missing or duplicate fitted-pair predictions")
    return members, measurements, predictions


def analyze(members, measurements, predictions):
    primary = members.loc[members.species.isin(PRIMARY_SPECIES)]
    indices = {(seed, policy): frame.set_index(["sequence_id", "sequence"]).probability
               for (seed, policy), frame in predictions.groupby(["replicate_seed", "policy"])}
    summaries, deletions, pairs, component_members = [], [], [], []
    for key, frame in primary.groupby(KEYS, sort=True):
        endpoint = dict(zip(KEYS, key))
        selected = frame.loc[frame.included].sort_values("sequence_id").copy()
        if (selected[["sequence_id", "component70", "label"]].isna().any().any()
                or selected.sequence_id.duplicated().any() or not selected.label.isin([0, 1]).all()):
            raise ValueError("Included members require distinct IDs and observed labels/components")
        selected["component70"] = selected.component70.astype(int)
        selected["label"] = selected.label.astype(int)
        index = pd.MultiIndex.from_frame(selected[["sequence_id", "sequence"]])
        scores = {p: np.array([indices[(s, p)].reindex(index).to_numpy() for s in SEEDS]) for p in POLICIES}
        for metric in ["AP", "P@10", "P@20"]:
            summary, rows, fitted = component_diagnostics(selected.label.to_numpy(), scores[POLICIES[0]],
                scores[POLICIES[1]], selected.sequence_id.to_numpy(), selected.component70.to_numpy(), metric)
            summaries.append({**endpoint, **summary})
            deletions.extend({**endpoint, **row} for row in rows)
            pairs.extend({**endpoint, **row} for row in fitted)
        component_members.extend({**endpoint, **row} for row in selected[
            ["measurement_id", "sequence_id", "sequence", "component70", "label"]].to_dict("records"))
    summary = pd.DataFrame(summaries)
    components = pd.DataFrame(component_members)
    influential = summary.loc[summary.metric.eq("AP") & summary.full_mean.notna(),
                              KEYS + ["most_influential_component70", "full_mean", "influential_deleted_mean"]]
    influential = influential.merge(components, left_on=KEYS + ["most_influential_component70"],
                                    right_on=KEYS + ["component70"], validate="one_to_many")
    source_fields = ["measurement_id", "peptide_id", "mic_value", "mic_relation", "mic_unit", "mic_original",
                     "sequence_source", "measurement_source", "modification", "curation_note",
                     "chemical_form_source", "publication_doi", "source_peptide_name", "source_activity_annotation"]
    influential = influential.merge(measurements[source_fields], on="measurement_id", validate="one_to_one")
    return {"endpoint_influence": summary, "component_deletions": pd.DataFrame(deletions),
            "per_construction_deletions": pd.DataFrame(pairs), "component_members": components,
            "influential_records": influential}


def availability(measurements, members):
    audit = measurements.drop(columns=["label"], errors="ignore").copy()
    numeric = pd.to_numeric(audit.mic_value, errors="coerce")
    resolved = numeric.notna() & np.isfinite(numeric) & numeric.gt(0) & audit.mic_relation.isin(["=", ">", ">=", "<", "<="])
    audit["outcome_availability"] = np.where(resolved, "numeric_or_censored_value_reported", "unresolved_nonnumeric_or_absent_reason_unknown")
    audit["confirmed_measurement_status"] = np.where(resolved, "reported_measurement", "unknown_not_inferred_untested_or_inactive")
    audit["source_sequence_unresolved"] = audit.exclusion_reason.str.contains("sequence_not_canonical")
    audit["source_strain_conflict"] = audit.exclusion_reason.str.contains("conflicting_strain")
    audit["source_unit_incompatible"] = audit.mic_unit.ne("uM")
    audit["source_value_conflict"] = audit.exclusion_reason.str.contains("conflicting_censoring|correspondence|conflicting_duplicate")
    audit = audit.merge(members[["measurement_id", "included", "label", "component70", "analysis_exclusion_reason"]],
                        on="measurement_id", validate="one_to_one")
    rows = []
    for key, frame in audit.groupby(KEYS, sort=True):
        included = frame.loc[frame.included]
        counts = {"n_candidate_measurement_cells": len(frame), "n_candidate_peptide_ids": frame.peptide_id.nunique(),
                  "n_nonempty_sequence_strings": frame.loc[frame.sequence.ne(""), "sequence"].nunique(),
                  "n_reported_numeric_or_censored_cells": int(frame.outcome_availability.eq("numeric_or_censored_value_reported").sum()),
                  "n_unresolved_or_absent_reason_unknown": int(frame.outcome_availability.ne("numeric_or_censored_value_reported").sum()),
                  "n_source_sequence_unresolved": int(frame.source_sequence_unresolved.sum()),
                  "n_source_strain_conflict": int(frame.source_strain_conflict.sum()),
                  "n_source_unit_incompatible": int(frame.source_unit_incompatible.sum()),
                  "n_source_value_conflict": int(frame.source_value_conflict.sum()),
                  "n_source_eligible": int(frame.eligible.sum()),
                  "n_censoring_ambiguous_among_eligible": int((frame.eligible & frame.label.isna()).sum()),
                  "n_known_label_among_eligible": int((frame.eligible & frame.label.notna()).sum()),
                  "n_exact_training_overlap": int(frame.analysis_exclusion_reason.eq("exact_training_overlap").sum()),
                  "n_direct70_additional_excluded": int(frame.analysis_exclusion_reason.eq("direct_sequence70_training_neighbor").sum()),
                  "n_included": len(included), "n_positive": int(included.label.eq(1).sum()),
                  "n_negative": int(included.label.eq(0).sum()), "n_components": included.component70.nunique(),
                  "complete_tested_candidate_population_known": False,
                  "n_actually_tested_total": np.nan,
                  "untested_or_unreported_distinction": "not_identified_by_frozen_cell_audit"}
        if counts["n_source_eligible"] != counts["n_known_label_among_eligible"] + counts["n_censoring_ambiguous_among_eligible"]:
            raise ValueError("Eligibility-to-label flow failed")
        if counts["n_known_label_among_eligible"] != len(included) + counts["n_exact_training_overlap"] + counts["n_direct70_additional_excluded"]:
            raise ValueError("Known-label-to-inclusion flow failed")
        rows.append({**dict(zip(KEYS, key)), **counts})
    flow = pd.DataFrame(rows)
    source_rows = []
    for study, frame in audit.groupby("study_id", sort=True):
        f = flow.loc[flow.study_id.eq(study)]
        record = {"study_id": study, "n_candidate_peptide_ids": frame.peptide_id.nunique(),
                  "n_nonempty_sequence_strings": frame.loc[frame.sequence.ne(""), "sequence"].nunique(),
                  "n_endpoints": len(f), "n_included_unique_sequences": frame.loc[frame.included, "sequence"].nunique(),
                  "complete_tested_candidate_population_known": False,
                  "n_actually_tested_total": np.nan,
                  "count_unit": "measurement_cells_except_explicit_candidate_or_sequence_counts"}
        for col in f:
            if col.startswith("n_") and col not in {"n_candidate_peptide_ids", "n_nonempty_sequence_strings", "n_components", "n_actually_tested_total"}:
                record[col] = int(f[col].sum())
        source_rows.append(record)
    return {"outcome_availability_records": audit, "outcome_availability": flow,
            "source_availability": pd.DataFrame(source_rows)}


def source_checks(root, records):
    """Check exact workbook cells, or already-curated figure reconciliation rows."""
    checks, paths, workbooks = [], set(), {}
    cells_path, sequence_path = FIXED_INPUTS[4], FIXED_INPUTS[5]
    cells = pd.read_csv(root / cells_path, keep_default_na=False)
    seqs = pd.read_csv(root / sequence_path, keep_default_na=False)
    mic_pattern = re.compile(r"\s*(>=|<=|>|<|=)?\s*(\d+(?:\.\d+)?)\s*\Z")
    def mic_tuple(value):
        match = mic_pattern.fullmatch(str(value))
        return (match[1] or "=", float(match[2])) if match else None
    for record in records.to_dict("records"):
        for field in ["sequence_source", "measurement_source"]:
            pointer = record[field]
            base = {"measurement_id": record["measurement_id"], "peptide_id": record["peptide_id"],
                    "field": field, "source_pointer": pointer}
            if record["study_id"] == "AmpDiffusion2025":
                if field == "sequence_source":
                    selected = seqs.loc[seqs.peptide_id.eq(record["peptide_id"])]
                    ok = len(selected) == 1 and selected.iloc[0].original_table_s1_sequence == record["sequence"]
                    raw = selected.iloc[0].original_table_s1_sequence if len(selected) == 1 else ""
                    location = f"{sequence_path.as_posix()}#CSV line {selected.index[0] + 2}" if len(selected) == 1 else ""
                else:
                    selected = cells.loc[cells.peptide_id.eq(record["peptide_id"]) & cells.strain.eq(record["strain"])]
                    raw = selected.iloc[0].original_figure2A_mic if len(selected) == 1 else ""
                    ok = len(selected) == 1 and mic_tuple(raw) == (record["mic_relation"], float(record["mic_value"]))
                    location = f"{cells_path.as_posix()}#CSV line {selected.index[0] + 2}" if len(selected) == 1 else ""
                checks.append({**base, "resolved_location": location, "raw_value": raw, "agrees": ok,
                               "check_scope": "archived_original_figure_or_table_reconciliation_not_fresh_visual_read"})
                continue
            relative, _, address = pointer.partition("#")
            path = root / relative
            path.resolve().relative_to(root.resolve())
            if path.suffix != ".xlsx" or "!" not in address:
                checks.append({**base, "resolved_location": pointer, "raw_value": "", "agrees": False,
                               "check_scope": "unsupported_source_pointer"})
                continue
            paths.add(path.relative_to(root))
            if relative not in workbooks:
                workbooks[relative] = openpyxl.load_workbook(path, data_only=True, read_only=True)
            sheet, cell = address.rsplit("!", 1)
            raw = workbooks[relative][sheet][cell].value
            ok = (str(raw) == record["sequence"] if field == "sequence_source" else
                  mic_tuple(raw) == (record["mic_relation"], float(record["mic_value"])))
            checks.append({**base, "resolved_location": pointer, "raw_value": raw, "agrees": ok,
                           "check_scope": "direct_archived_workbook_cell_read"})
    for workbook in workbooks.values():
        workbook.close()
    return pd.DataFrame(checks), paths


def bootstrap_metadata(reference):
    """Distinguish skipped interval gates from attempted but undefined resamples."""
    bootstrap = reference[KEYS + ["metric", "valid_resamples", "requested_resamples", "interval_reason", "uncertainty_scope"]].copy()
    reason = bootstrap.interval_reason.fillna("")
    attempted = reason.isin(["", "no_valid_two_class_resamples"]) & bootstrap.requested_resamples.gt(0)
    bootstrap["attempted_resamples"] = np.where(attempted, bootstrap.requested_resamples, 0)
    bootstrap["undefined_resample_fraction"] = np.where(
        attempted, 1 - bootstrap.valid_resamples / bootstrap.attempted_resamples.replace(0, np.nan), np.nan)
    return bootstrap.rename(columns={c: f"frozen_AP_bootstrap_{c}" for c in bootstrap if c not in KEYS + ["metric"]})


def compute(root):
    members, measurements, predictions = load(root)
    tables = analyze(members, measurements, predictions)
    tables.update(availability(measurements, members))
    tables["source_record_checks"], raw_paths = source_checks(root, tables["influential_records"])
    reference = pd.read_csv(root / FIXED_INPUTS[1])
    reference = reference.loc[reference.inference_role.eq("primary") & reference.metric.eq("AP")]
    calculated = tables["endpoint_influence"].query("metric == 'AP'")
    merged = calculated.merge(reference, on=KEYS, suffixes=("", "_reference"), validate="one_to_one", how="outer", indicator=True)
    if len(merged) != 29 or not merged._merge.eq("both").all() or not np.allclose(merged.full_mean, merged["mean"], atol=1e-12, rtol=0, equal_nan=True):
        raise ValueError("Primary endpoint inventory or historical mean AP differs")
    for col in ["n", "n_positive", "n_negative", "n_components"]:
        if not merged[col].equals(merged[f"{col}_reference"]):
            raise ValueError(f"Historical support differs: {col}")
    bootstrap = bootstrap_metadata(reference)
    tables["endpoint_influence"] = tables["endpoint_influence"].merge(bootstrap, on=KEYS + ["metric"], how="left", validate="one_to_one")
    checks = tables["source_record_checks"]
    if not checks.agrees.all():
        raise ValueError("Influential source-record agreement failed")
    defined = calculated.loc[calculated.full_mean.notna()]
    verification = {"schema_version": 1, "primary_endpoints": len(calculated),
                    "estimable_AP_endpoints": len(defined), "empty_endpoints": int(calculated.n.eq(0).sum()),
                    "one_class_endpoints": int(calculated.undefined_reason.eq("one_class_endpoint").sum()),
                    "endpoints_with_AP_sign_flip": int(defined.n_strict_sign_flips.gt(0).sum()),
                    "AP_component_deletions": int(defined.n_deletions.sum()),
                    "undefined_AP_deletions_from_estimable_endpoints": int(defined.n_undefined_deletions.sum()),
                    "full_AP_historical_reference_agrees_atol": 1e-12,
                    "source_record_checks_agree": bool(checks.agrees.all()),
                    "source_record_checks": len(checks), "no_retraining_or_ensemble": True,
                    "post_hoc_diagnostic_not_confidence_interval": True,
                    "biological_replication_or_acceptance_claimed": False}
    return tables, raw_paths, verification


def plot(output, tables):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    frame = tables["endpoint_influence"].query("metric == 'AP'").dropna(subset=["full_mean"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 6.5), layout="constrained")
    for i, row in frame.iterrows():
        ax.plot([row.minimum_deleted_mean, row.maximum_deleted_mean], [i, i], color="#58788c", linewidth=2)
        ax.scatter(row.full_mean, i, color="#b34a3c", s=35, zorder=3)
    labels = [f"{r.study_id} | {r.strain.replace('Escherichia coli ', 'E. coli ').replace('Staphylococcus aureus ', 'S. aureus ')}  ({r.n_positive}+/{r.n_negative}−; {r.n_components} components)" for r in frame.itertuples()]
    ax.set_yticks(range(len(frame)), labels, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color="black", linewidth=.8, linestyle="--")
    ax.set_xlabel("Mean of ten paired AP differences: fully matched − unmatched")
    ax.set_title("Frozen 70% component deletion diagnostic (post hoc)")
    fig.supxlabel("Red point: complete cohort. Line: range after deleting one component; not a confidence interval.\nHydrAMP has only three components; undefined one-class deletions are retained in CSV outputs.", fontsize=9)
    for suffix in ["png", "pdf"]:
        fig.savefig(output / f"endpoint_influence.{suffix}", dpi=200)
    plt.close(fig)


def inventory(root, raw_paths):
    return {p.as_posix(): sha256(root / p) for p in sorted(set(FIXED_INPUTS) | raw_paths)}


def build(root):
    output = root / OUTPUT
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output exists; use verify or a new version, never overwrite a diagnostic")
    tables, raw_paths, verified = compute(root)
    inputs_before = inventory(root, raw_paths)
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(output / f"{name}.csv", index=False, lineterminator="\n")
    plot(output, tables)
    (output / "verification.json").write_text(json.dumps(verified, indent=2) + "\n", encoding="utf-8")
    if inputs_before != inventory(root, raw_paths):
        raise ValueError("Inputs changed during diagnostic generation")
    manifest = {"schema_version": 1, "inputs_sha256": inputs_before,
                "outputs_sha256": {p.name: sha256(p) for p in sorted(output.iterdir())},
                "runtime": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                            "openpyxl": openpyxl.__version__, "scikit-learn": package_version("scikit-learn"),
                            "matplotlib": package_version("matplotlib")},
                "scope": "post_hoc_component_deletion_and_outcome_availability_from_fixed_predictions"}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return verify(root)


def verify(root):
    output = root / OUTPUT
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if set(p.name for p in output.iterdir()) != set(manifest["outputs_sha256"]) | {"manifest.json"}:
        raise ValueError("Unexpected output inventory")
    for name, digest in manifest["inputs_sha256"].items():
        if sha256(root / name) != digest:
            raise ValueError(f"Input hash changed: {name}")
    for name, digest in manifest["outputs_sha256"].items():
        if sha256(output / name) != digest:
            raise ValueError(f"Output hash changed: {name}")
    tables, raw_paths, verified = compute(root)
    if inventory(root, raw_paths) != manifest["inputs_sha256"]:
        raise ValueError("Input inventory changed")
    for name, expected in tables.items():
        saved = pd.read_csv(output / f"{name}.csv")
        expected = pd.read_csv(StringIO(expected.to_csv(index=False)))
        pd.testing.assert_frame_equal(saved, expected, check_exact=False, atol=1e-12, rtol=0)
    if verified != json.loads((output / "verification.json").read_text(encoding="utf-8")):
        raise ValueError("Verification counts changed")
    return {**verified, "input_output_hashes_verified": True, "all_tabular_outputs_recomputed": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build", "verify"])
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps((build if args.command == "build" else verify)(args.root.resolve()), indent=2))


if __name__ == "__main__":
    main()
