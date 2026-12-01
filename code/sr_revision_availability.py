"""Source-resolved APEX outcome-availability diagnostics, without relabeling N.A."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

import bib_benchmark as benchmark
import bib_external_evaluation as external
from feature_extraction import extract_feature_matrix

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/bib_revision/scientific_reports_revision_20261114/availability"
AUDIT = ROOT / "results/bib_revision/endpoint_influence_20261011/outcome_availability_records.csv"
TRANSFER = ROOT / "results/bib_revision/background_assay_transfer_20260914/predictions/probabilities.csv"
OLD_EXTERNAL = ROOT / "results/bib_revision/assay_transfer_20260914/prepared"
REGENERATED = ROOT / "results/bib_revision/reuse_control_20261011/features"
MODELS = ROOT / "results/bib_revision/background_esm_20260914_run2/models"
KEYS = ["study_id", "assay_id", "species", "strain"]
SEEDS = tuple(range(1042, 1052))
POLICIES = benchmark.POLICIES
REPORTED = "numeric_or_censored_value_reported"


def canonical(sequence: str) -> bool:
    return 10 <= len(sequence) <= 100 and set(sequence) <= benchmark.CANONICAL


def load_audit() -> pd.DataFrame:
    audit = pd.read_csv(AUDIT, keep_default_na=False)
    audit = audit.loc[audit.study_id.eq("apex_2024")].copy()
    if audit.duplicated(KEYS + ["peptide_id"]).any():
        raise ValueError("Duplicate peptide in a candidate endpoint")
    if audit.groupby("peptide_id").sequence.nunique().ne(1).any():
        raise ValueError("Peptide identity changes between endpoints")
    audit["in_model_scope"] = audit.sequence.map(canonical)
    audit["reported_outcome"] = audit.outcome_availability.eq(REPORTED)
    if not audit.loc[~audit.reported_outcome, "mic_original"].eq("N.A.").all():
        raise ValueError("Unresolved cell inventory changed")
    return audit


def pinned_vectors() -> dict[str, np.ndarray]:
    receipt_path = REGENERATED.parent / "features_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt["status"] != "complete" or not receipt["all_regenerated"]:
        raise ValueError("Archived pinned feature generation is incomplete")
    for name, expected in receipt["output_sha256"].items():
        if benchmark.digest(REGENERATED.parent / name) != expected:
            raise ValueError("Archived pinned feature output changed")
    vectors = {}
    for kind in ("training", "external"):
        with np.load(REGENERATED / f"{kind}.npz", allow_pickle=False) as archive:
            sequences, matrix = archive["sequences"].tolist(), archive["ESM"]
            if matrix.shape != (len(sequences), 1280) or not np.isfinite(matrix).all():
                raise ValueError("Invalid archived pinned vectors")
            for sequence, vector in zip(sequences, matrix):
                if sequence in vectors and not np.array_equal(vectors[sequence], vector):
                    raise ValueError("Overlapping pinned vectors disagree")
                vectors[sequence] = vector
    return vectors


def prepare(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    audit = load_audit()
    vectors = pinned_vectors()
    sequences = sorted(set(audit.loc[audit.in_model_scope, "sequence"]))
    request = pd.DataFrame({"sequence": [s for s in sequences if s not in vectors]})
    protocol = {
        "status": "specified_before_score_extension",
        "source": str(AUDIT.relative_to(ROOT)),
        "source_sha256": benchmark.digest(AUDIT),
        "definition": "reported numeric/censored source MIC versus literal N.A.; unknown reason",
        "grouping": KEYS,
        "model_scope": "canonical uppercase 10-100 residues; shorter candidates separately inventoried",
        "covariates": ["length", "net_charge", "mean_hydrophobicity"],
        "frozen_models": "40 archived ESM_LR models; 4 policies x 10 construction seeds; no refitting",
        "score_comparison": "per-construction probability and percentile rank; means descriptive only",
        "effect": "reported minus unresolved pooled-SD standardized mean difference and rank-biserial effect",
        "inference": "no pooled-cell independence, missingness mechanism, causal claim, or outcome imputation",
        "n_candidate_peptides": int(audit.peptide_id.nunique()),
        "n_model_scope_peptides": len(sequences),
        "n_additional_pinned_vectors_required": len(request),
    }
    path = output / "protocol.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Availability protocol drift")
    benchmark.write_json(path, protocol)
    benchmark.write_csv(output / "additional_sequences.csv", request)
    benchmark.write_csv(output / "candidate_records.csv", audit)
    print(json.dumps(protocol, indent=2), flush=True)


def contrast(values: np.ndarray, reported: np.ndarray) -> dict:
    values = np.asarray(values, dtype=float)
    reported = np.asarray(reported, dtype=bool)
    if values.shape != reported.shape or not np.isfinite(values).all():
        raise ValueError("Availability contrast requires aligned finite values")
    observed, unresolved = values[reported], values[~reported]
    result = {"n_reported": len(observed), "n_unresolved": len(unresolved),
              "reported_mean": float(observed.mean()) if len(observed) else np.nan,
              "unresolved_mean": float(unresolved.mean()) if len(unresolved) else np.nan,
              "reported_median": float(np.median(observed)) if len(observed) else np.nan,
              "unresolved_median": float(np.median(unresolved)) if len(unresolved) else np.nan,
              "standardized_mean_difference": np.nan, "rank_biserial": np.nan,
              "undefined_reason": ""}
    if min(len(observed), len(unresolved)) == 0:
        result["undefined_reason"] = "one_availability_group_empty"
        return result
    result["rank_biserial"] = float(2 * roc_auc_score(reported, values) - 1)
    if min(len(observed), len(unresolved)) < 2:
        result["undefined_reason"] = "pooled_sd_requires_at_least_two_per_group"
        return result
    variance = ((len(observed) - 1) * observed.var(ddof=1)
                + (len(unresolved) - 1) * unresolved.var(ddof=1)) / (len(values) - 2)
    if variance <= 0:
        result["undefined_reason"] = "zero_pooled_variance"
    else:
        result["standardized_mean_difference"] = float((observed.mean() - unresolved.mean()) / np.sqrt(variance))
    return result


def analyze(output: Path, additional_features: Path) -> None:
    prepare(output)
    audit = load_audit()
    universe = audit[["peptide_id", "assay_id", "sequence", "in_model_scope"]].drop_duplicates().copy()
    sequences = sorted(set(universe.loc[universe.in_model_scope, "sequence"]))
    vectors = pinned_vectors()
    receipt_path = additional_features.with_name("receipt.json")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if (receipt["status"] != "complete" or receipt["vectors_sha256"] != benchmark.digest(additional_features)
            or receipt["n_inherited_historical"] != 0 or receipt["model"] != external.ESM_MODEL
            or receipt["revision"] != external.ESM_REVISION):
        raise ValueError("Additional feature provenance is not pinned and verified")
    with np.load(additional_features, allow_pickle=False) as archive:
        new_sequences, new_matrix = archive["sequences"].tolist(), archive["ESM"]
        if len(new_sequences) != len(set(new_sequences)) or new_matrix.shape != (len(new_sequences), 1280):
            raise ValueError("Additional pinned vectors have wrong shape or duplicate keys")
        if not np.isfinite(new_matrix).all():
            raise ValueError("Additional pinned vectors are not finite")
        for sequence, vector in zip(new_sequences, new_matrix):
            if sequence in vectors and not np.array_equal(vectors[sequence], vector):
                raise ValueError("Additional features disagree with existing pinned vectors")
            vectors[sequence] = vector
    if set(sequences) - set(vectors):
        raise ValueError("APEX canonical score coverage is incomplete")
    matrix = np.stack([vectors[sequence] for sequence in sequences]).astype(np.float32)
    external_universe = pd.read_csv(OLD_EXTERNAL / "universe.csv")
    old_index = {s: i for i, s in enumerate(external_universe.sequence)}
    overlap = [s for s in sequences if s in old_index]
    with np.load(OLD_EXTERNAL / "features.npz", allow_pickle=False) as archive:
        old_matrix = archive["ESM"][[old_index[s] for s in overlap]]
    compatibility = external.compare_embeddings(old_matrix, np.stack([vectors[s] for s in overlap]))
    compatibility.update(n_overlap=len(overlap), scope="all overlap peptides; historical external features versus pinned regenerated features")
    benchmark.write_json(output / "embedding_compatibility.json", compatibility)
    if not compatibility["passed"]:
        raise ValueError("Pinned extension is incompatible with frozen historical model features")
    descriptor_matrix = extract_feature_matrix(universe.sequence.tolist(), "all")
    for name, index in [("length", 429), ("net_charge", 424), ("mean_hydrophobicity", 420)]:
        universe[name] = descriptor_matrix[:, index]
    benchmark.write_csv(output / "sequence_covariates.csv", universe)
    frames, inputs = [], {str(AUDIT.relative_to(ROOT)): benchmark.digest(AUDIT),
                          str(additional_features.relative_to(ROOT)): benchmark.digest(additional_features),
                          str(receipt_path.relative_to(ROOT)): benchmark.digest(receipt_path)}
    for seed in SEEDS:
        for policy in POLICIES:
            path = MODELS / str(seed) / policy / "ESM_LR/model.joblib"
            inputs[str(path.relative_to(ROOT))] = benchmark.digest(path)
            estimator = joblib.load(path)
            if set(estimator.classes_) != {0, 1}:
                raise ValueError("Model classes changed")
            with threadpool_limits(limits=2):
                score = estimator.predict_proba(matrix)[:, list(estimator.classes_).index(1)]
            if not np.isfinite(score).all() or not np.logical_and(score >= 0, score <= 1).all():
                raise ValueError("Invalid extended probabilities")
            frames.append(pd.DataFrame({"sequence": sequences, "replicate_seed": seed,
                                       "policy": policy, "model": "ESM_LR", "probability": score}))
    predictions = pd.concat(frames, ignore_index=True)
    benchmark.write_csv(output / "probabilities.csv", predictions)
    historical = pd.read_csv(TRANSFER)
    historical = historical.loc[historical.model.eq("ESM_LR") & historical.sequence.isin(sequences)]
    validation = predictions.merge(historical[["sequence", "replicate_seed", "policy", "probability"]],
                                   on=["sequence", "replicate_seed", "policy"], suffixes=("_pinned", "_historical"), validate="one_to_one")
    if len(validation) != len(overlap) * len(SEEDS) * len(POLICIES):
        raise ValueError("Historical score compatibility coverage is incomplete")
    validation["absolute_probability_difference"] = (validation.probability_pinned - validation.probability_historical).abs()
    benchmark.write_csv(output / "score_compatibility.csv", validation)
    covariates, full_covariates, score_rows, coverage_rows = [], [], [], []
    for key, frame in audit.groupby(KEYS, sort=True):
        endpoint = dict(zip(KEYS, key))
        historical_scored = frame.sequence.isin(set(historical.sequence))
        coverage_rows.append({**endpoint, "n_candidate_cells": len(frame),
            "n_reported": int(frame.reported_outcome.sum()), "n_unresolved": int((~frame.reported_outcome).sum()),
            "n_out_of_model_scope": int((~frame.in_model_scope).sum()),
            "n_reported_out_of_scope": int((frame.reported_outcome & ~frame.in_model_scope).sum()),
            "n_unresolved_out_of_scope": int((~frame.reported_outcome & ~frame.in_model_scope).sum()),
            "n_reported_in_scope": int((frame.reported_outcome & frame.in_model_scope).sum()),
            "n_unresolved_in_scope": int((~frame.reported_outcome & frame.in_model_scope).sum()),
            "n_reported_historical_scores": int((frame.reported_outcome & historical_scored).sum()),
            "n_unresolved_historical_scores": int((~frame.reported_outcome & historical_scored).sum()),
            "n_scored": int(frame.in_model_scope.sum())})
        # Model-scope comparisons keep the same denominator as their score comparison.
        selected = frame.loc[frame.in_model_scope].merge(universe.drop(columns="assay_id"),
            on=["peptide_id", "sequence", "in_model_scope"], validate="one_to_one")
        full_inventory = frame.merge(universe.drop(columns="assay_id"),
            on=["peptide_id", "sequence", "in_model_scope"], validate="one_to_one")
        for variable in ("length", "net_charge", "mean_hydrophobicity"):
            covariates.append({**endpoint, "variable": variable,
                               **contrast(selected[variable].to_numpy(), selected.reported_outcome.to_numpy())})
            full_covariates.append({**endpoint, "variable": variable,
                **contrast(full_inventory[variable].to_numpy(), full_inventory.reported_outcome.to_numpy())})
        scored = selected[["sequence", "reported_outcome"]].merge(predictions, on="sequence", validate="one_to_many")
        for (policy, seed), fitted in scored.groupby(["policy", "replicate_seed"], sort=True):
            for variable, values in [("probability", fitted.probability.to_numpy()),
                                     ("within_batch_percentile_rank", rankdata(fitted.probability, method="average") / len(fitted))]:
                score_rows.append({**endpoint, "policy": policy, "replicate_seed": seed,
                    "variable": variable, **contrast(values, fitted.reported_outcome.to_numpy())})
    covariates, score_effects = pd.DataFrame(covariates), pd.DataFrame(score_rows)
    coverage = pd.DataFrame(coverage_rows)
    inventory = audit.groupby(["assay_id", "in_model_scope", "outcome_availability", "mic_relation"],
        dropna=False).size().reset_index(name="n_cells")
    inventory["interpretation"] = np.where(inventory.outcome_availability.eq(REPORTED),
        "numeric source MIC; censoring shown by relation", "literal N.A.; absent reason unknown")
    benchmark.write_csv(output / "outcome_inventory.csv", inventory)
    summary_keys = KEYS + ["policy", "variable"]
    score_summary = score_effects.groupby(summary_keys, sort=True).agg(
        n_reported=("n_reported", "first"), n_unresolved=("n_unresolved", "first"),
        reported_mean=("reported_mean", "mean"), unresolved_mean=("unresolved_mean", "mean"),
        smd_mean=("standardized_mean_difference", "mean"), smd_min=("standardized_mean_difference", "min"),
        smd_max=("standardized_mean_difference", "max"), rank_biserial_mean=("rank_biserial", "mean"),
        n_defined_constructions=("standardized_mean_difference", "count")).reset_index()
    for name, frame in [("coverage", coverage), ("covariate_contrasts", covariates),
                        ("covariate_contrasts_full_inventory", pd.DataFrame(full_covariates)),
                        ("score_contrasts", score_effects), ("score_summary", score_summary)]:
        benchmark.write_csv(output / f"{name}.csv", frame)
    selected = score_summary.loc[score_summary.assay_id.eq("apex_selected")
        & score_summary.policy.eq("fully_matched") & score_summary.variable.eq("probability")]
    texts = ["# APEX outcome availability", "", "Descriptive comparisons; N.A. is unresolved, not inactive or confirmed untested.",
        f"- All {len(audit)} candidate cells / {audit.peptide_id.nunique()} peptides inventoried.",
        "- Separate full-inventory covariate contrasts include all 118 peptides, including the 34 short candidates; primary covariate contrasts retain the 84-peptide score-comparison scope.",
        f"- Scored all {len(sequences)} canonical 10-100mers with all 40 frozen ESM models; 34 shorter score-selected peptides remain out of scope.",
        f"- Historical versus pinned feature compatibility passed on {len(overlap)} overlap peptides.",
        f"- Maximum overlap probability difference: {validation.absolute_probability_difference.max():.8g}.",
        "- No outcome imputation, selection mechanism, causal explanation, or missing-at-random conclusion is identified.", "",
        "Selected-batch fully matched score standardized mean differences (reported minus unresolved):"]
    texts += [f"- {row.strain}: n={row.n_reported}/{row.n_unresolved}; mean SMD {row.smd_mean:.3f}, construction range [{row.smd_min:.3f}, {row.smd_max:.3f}]."
              for row in selected.itertuples()]
    (output / "summary.md").write_text("\n".join(texts) + "\n", encoding="utf-8")
    for path in [Path(__file__), ROOT / "code/feature_extraction.py", ROOT / "code/bib_external_evaluation.py",
                 TRANSFER, OLD_EXTERNAL / "features.npz", OLD_EXTERNAL / "universe.csv",
                 REGENERATED / "external.npz", REGENERATED / "training.npz", REGENERATED / "embedding_metadata.json",
                 REGENERATED.parent / "features_receipt.json"]:
        inputs[str(path.relative_to(ROOT))] = benchmark.digest(path)
    outputs = {p.name: benchmark.digest(p) for p in output.iterdir() if p.is_file() and p.name != "manifest.json"}
    benchmark.write_json(output / "manifest.json", {"status": "complete", "inputs_sha256": inputs,
        "outputs_sha256": outputs, "runtime": benchmark.versions(), "new_fits": 0,
        "model_score_caveat": "Historical frozen models; scoring pipeline pinned and overlap compatibility checked; no hidden outcome recovery."})
    print("\n".join(texts), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "analyze"])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--additional-features", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.output)
    elif args.additional_features is None:
        parser.error("analyze requires --additional-features")
    else:
        analyze(args.output, args.additional_features.resolve())


if __name__ == "__main__":
    main()
