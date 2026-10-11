"""Recompute public assay metrics without training data, model weights, or network.

This implementation intentionally uses no internal benchmark metric helpers.
It checks the released file inventory, derives labels from native-unit MICs,
and compares per-model scores and mean paired contrasts with archived outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
SEEDS = tuple(range(1042, 1052))
POLICIES = ("original_unmatched", "length_only_matched", "covariate_only_matched", "fully_matched")
MODELS = ("ESM_LR", "descriptors35_LR", "covariates_LR")
KEYS = ["study_id", "species", "strain", "threshold", "filter", "design_phase", "model", "policy", "replicate_seed"]
ASSAY_KEYS = ["study_id", "assay_id", "species", "strain"]
REUSE_CONDITIONS = ("original_unmatched", "fully_matched", "reuse_random_21011", "reuse_random_21012", "reuse_random_21013")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_inventory(root: Path) -> int:
    manifest = json.loads((root / "metadata/public_inventory.json").read_text(encoding="utf-8"))
    seen = set()
    for item in manifest["files"]:
        name = item["path"]
        relative = PurePosixPath(name)
        if name in seen or relative.is_absolute() or "\\" in name or ":" in name or any(p in {"", ".", ".."} for p in name.split("/")):
            raise ValueError(f"Unsafe or duplicate inventory path: {name}")
        seen.add(name)
        path = root / relative
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError(f"Missing or unsafe file: {name}")
        if path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
            raise ValueError(f"Public artifact changed: {name}")
    if not seen:
        raise ValueError("Empty public inventory")
    return len(seen)


def native_labels(values: np.ndarray, relations: np.ndarray, threshold: float) -> np.ndarray:
    """No generic missing-as-inactive rule and no mass-to-molar conversion."""
    values = np.asarray(values, dtype=float)
    relations = np.asarray(relations, dtype=str)
    if values.shape != relations.shape or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Invalid native concentration")
    labels = np.full(len(values), np.nan)
    exact = relations == "="
    labels[exact] = values[exact] <= threshold
    labels[(relations == ">") & (values >= threshold)] = 0
    labels[(relations == ">=") & (values > threshold)] = 0
    labels[(relations == "<") & (values <= threshold)] = 1
    labels[(relations == "<=") & (values <= threshold)] = 1
    if np.isnan(labels).any():
        raise ValueError("Unknown or threshold-ambiguous MIC must not become an inactive label")
    return labels.astype(int)


def boolean(values: pd.Series) -> np.ndarray:
    if not values.isin([True, False]).all():
        raise ValueError("Cohort flags must be explicit Boolean values")
    return values.to_numpy(dtype=bool)


def validate_predictions(predictions: pd.DataFrame, identities: set[str]) -> None:
    if predictions.duplicated(["identity", "replicate_seed", "policy", "model"]).any():
        raise ValueError("Duplicate model/peptide score")
    scores = predictions.probability.to_numpy(dtype=float)
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Invalid probability")
    required = {(seed, policy, model) for seed in SEEDS for policy in POLICIES for model in MODELS}
    groups = predictions.groupby(["replicate_seed", "policy", "model"])
    if set(groups.groups) != required:
        raise ValueError("Incomplete frozen 120-model prediction inventory")
    for _, frame in groups:
        if set(frame.identity) != identities:
            raise ValueError("Missing or unexpected peptide score")


def compute_metrics(measurements: pd.DataFrame, predictions: pd.DataFrame, thresholds: list[int], filters: list[str], phases: bool) -> pd.DataFrame:
    validate_predictions(predictions, set(measurements.identity))
    lookup = {(seed, policy, model): frame.set_index("identity").probability
              for (seed, policy, model), frame in predictions.groupby(["replicate_seed", "policy", "model"])}
    rows = []
    for (study, species, strain), endpoint in measurements.groupby(["study_id", "species", "strain"]):
        if endpoint.identity.duplicated().any():
            raise ValueError("Duplicate peptide in an assay endpoint")
        for threshold in thresholds:
            labelled = endpoint.assign(label=native_labels(endpoint.mic_value, endpoint.mic_relation, threshold))
            for filter_name in filters:
                selected = labelled.loc[boolean(labelled[filter_name])]
                subsets = [("all_published", selected)]
                if phases:
                    subsets += list(selected.groupby("design_phase"))
                for phase, frame in subsets:
                    labels = frame.label.to_numpy(dtype=int)
                    defined = len(np.unique(labels)) == 2
                    for seed in SEEDS:
                        for policy in POLICIES:
                            for model in MODELS:
                                probabilities = frame.identity.map(lookup[(seed, policy, model)]).to_numpy(dtype=float)
                                if not np.isfinite(probabilities).all():
                                    raise ValueError("Failed score/measurement join")
                                rows.append({"study_id": study, "species": species, "strain": strain, "threshold": threshold,
                                             "filter": filter_name, "design_phase": phase, "model": model, "policy": policy,
                                             "replicate_seed": seed, "n": len(labels), "n_positive": int(labels.sum()),
                                             "n_negative": int(len(labels) - labels.sum()),
                                             "AP": average_precision_score(labels, probabilities) if defined else np.nan,
                                             "AUROC": roc_auc_score(labels, probabilities) if defined else np.nan})
    return pd.DataFrame(rows)


def compare_frames(actual: pd.DataFrame, expected: pd.DataFrame, keys: list[str], values: list[str]) -> float:
    if actual.duplicated(keys).any() or expected.duplicated(keys).any():
        raise ValueError("Duplicate result identity")
    merged = actual.merge(expected, on=keys, how="outer", suffixes=("_replayed", "_expected"), indicator=True, validate="one_to_one")
    if not (merged._merge == "both").all():
        raise ValueError("Archived and replayed result inventories differ")
    maximum = 0.0
    for column in values:
        left = merged[column + "_replayed"].to_numpy(dtype=float)
        right = merged[column + "_expected"].to_numpy(dtype=float)
        if not np.array_equal(np.isnan(left), np.isnan(right)) or np.isinf(left).any() or np.isinf(right).any():
            raise ValueError(f"Undefined metric semantics differ: {column}")
        valid = np.isfinite(left)
        if not np.allclose(left[valid], right[valid], rtol=0, atol=1e-12):
            raise ValueError(f"Replayed metric disagrees with archived output: {column}")
        if valid.any():
            maximum = max(maximum, float(np.max(np.abs(left[valid] - right[valid]))))
    return maximum


def paired_contrasts(metrics: pd.DataFrame) -> pd.DataFrame:
    keys = [k for k in KEYS if k not in {"policy", "replicate_seed"}]
    rows = []
    for identity, frame in metrics.groupby(keys):
        for metric in ["AP", "AUROC"]:
            pivot = frame.pivot(index="replicate_seed", columns="policy", values=metric)
            if set(pivot.index) != set(SEEDS):
                raise ValueError("Paired contrast requires all ten construction seeds")
            differences = pivot.fully_matched - pivot.original_unmatched
            # Undefined phases remain undefined, and do not silently drop seeds.
            mean = float(differences.mean()) if differences.notna().all() else np.nan
            rows.append({**dict(zip(keys, identity)), "metric": metric, "mean": mean})
    return pd.DataFrame(rows)


def replay_dataset(root: Path, dataset: str, output: Path) -> dict:
    if dataset == "micromolar":
        return replay_micromolar(root, output)
    if dataset == "reuse_control":
        return replay_reuse(root, output)
    if dataset == "ampdiffusion":
        directory = root / "data/public/ampdiffusion"
        measurements = pd.read_csv(directory / "measurements.csv").rename(columns={"sequence_sha256": "identity"})
        predictions = pd.read_csv(directory / "probabilities.csv").rename(columns={"sequence_sha256": "identity"})
        expected = pd.read_csv(directory / "expected_metrics.csv").rename(columns={"threshold_uM": "threshold"}).assign(design_phase="all_published")
        expected_contrasts = pd.read_csv(directory / "expected_contrasts.csv").rename(columns={"threshold_uM": "threshold"}).assign(design_phase="all_published")
        if set(measurements.mic_unit) != {"uM"}:
            raise ValueError("AMP-Diffusion concentrations changed units")
        thresholds, filters, phases = [32], ["sequence70_disjoint"], False
    elif dataset == "nagarajan":
        directory = root / "data/bib_revision/independent_source_20261011"
        measurements = pd.read_csv(directory / "nagarajan2019_curated_measurements.csv")
        measurements = measurements.loc[boolean(measurements.primary_species_eligible)]
        if set(measurements.endpoint_type) != {"MIC"} or set(measurements.mic_unit) != {"ug/mL"}:
            raise ValueError("Native MIC endpoint/unit contract changed")
        cohorts = pd.read_csv(directory / "cohorts.csv")
        count = len(measurements)
        measurements = measurements.merge(cohorts, on="sequence", validate="many_to_one").rename(columns={"sequence": "identity"})
        if len(measurements) != count:
            raise ValueError("Primary observations missing from public cohort")
        predictions = pd.read_csv(directory / "probabilities.csv").rename(columns={"sequence": "identity"})
        expected = pd.read_csv(directory / "per_model_metrics.csv").rename(columns={"threshold_ug_mL": "threshold"})
        expected_contrasts = pd.read_csv(directory / "endpoint_summary.csv").rename(columns={"threshold_ug_mL": "threshold"})
        thresholds, filters, phases = [16, 32, 64], ["sequence70_disjoint", "exact_disjoint"], True
    else:
        raise ValueError(f"Unknown released dataset: {dataset}")
    actual = compute_metrics(measurements, predictions, thresholds, filters, phases)
    error = compare_frames(actual, expected, KEYS, ["n", "n_positive", "n_negative", "AP", "AUROC"])
    contrasts = paired_contrasts(actual)
    contrast_keys = [k for k in KEYS if k not in {"policy", "replicate_seed"}] + ["metric"]
    contrast_error = compare_frames(contrasts, expected_contrasts, contrast_keys, ["mean"])
    output.mkdir(parents=True, exist_ok=True)
    actual.to_csv(output / f"{dataset}_metrics.csv", index=False)
    contrasts.to_csv(output / f"{dataset}_contrasts.csv", index=False)
    return {"dataset": dataset, "metric_rows_recomputed": len(actual), "paired_contrasts_recomputed": len(contrasts),
            "largest_absolute_difference": max(error, contrast_error), "status": "verified",
            "uncertainty_intervals_recomputed": False, "model_fits_recomputed": False,
            "alignment_cohorts_recomputed": False, "labels_recomputed_from_native_MIC": True}


def micromolar_members(measurements: pd.DataFrame, cohorts: pd.DataFrame) -> pd.DataFrame:
    """Derive primary labels only for source-eligible native micromolar cells."""
    if measurements.measurement_id.duplicated().any() or cohorts.sequence_sha256.duplicated().any():
        raise ValueError("Duplicate measurement or cohort identity")
    if cohorts.sequence_id.duplicated().any():
        raise ValueError("Duplicate cohort sequence identifier")
    frame = measurements.merge(cohorts, on="sequence_sha256", how="left", validate="many_to_one")
    eligible = boolean(frame.eligible)
    if set(frame.loc[eligible, "mic_unit"]) != {"uM"}:
        raise ValueError("Eligible primary cells must use native micromolar units")
    if frame.loc[eligible, ["sequence_id", "component70", "sequence70_disjoint"]].isna().any().any():
        raise ValueError("Eligible source measurement lacks a frozen cohort")
    labels = np.full(len(frame), np.nan)
    labels[eligible] = native_labels(frame.loc[eligible, "mic_value"], frame.loc[eligible, "mic_relation"], 32)
    frame["label"] = labels
    frame["included"] = False
    frame.loc[eligible, "included"] = boolean(frame.loc[eligible, "sequence70_disjoint"])
    # Unknown cells retain their source text but acquire neither a label nor membership.
    return frame


def rank_precision(labels: np.ndarray, scores: np.ndarray, ids: np.ndarray, k: int) -> float:
    """The predeclared deterministic tie rule uses source-universe identifiers."""
    if len(labels) == 0:
        return np.nan
    chosen = np.lexsort((np.asarray(ids, dtype=str), -np.asarray(scores)))[:min(k, len(labels))]
    return float(np.asarray(labels)[chosen].mean())


def mean_policy_difference(labels, unmatched, matched, ids, metric):
    labels = np.asarray(labels, dtype=int)
    if len(labels) == 0 or (metric == "AP" and len(np.unique(labels)) < 2):
        return np.nan
    if metric == "AP":
        scorer = lambda score: average_precision_score(labels, score)
    else:
        scorer = lambda score: rank_precision(labels, score, ids, int(metric[2:]))
    return float(np.mean([scorer(m) - scorer(u) for u, m in zip(unmatched, matched)]))


def public_component_deletions(labels, unmatched, matched, ids, components) -> list[dict]:
    """Remove every member of each frozen component before rescoring ten pairs."""
    labels, ids, components = np.asarray(labels), np.asarray(ids), np.asarray(components)
    unmatched, matched = np.asarray(unmatched), np.asarray(matched)
    if unmatched.shape != (10, len(labels)) or matched.shape != unmatched.shape:
        raise ValueError("Component deletion requires ten aligned model pairs")
    if components.shape != labels.shape or pd.isna(components).any():
        raise ValueError("Missing frozen component assignment")
    rows = []
    for metric in ("AP", "P@10", "P@20"):
        full = mean_policy_difference(labels, unmatched, matched, ids, metric)
        for component in sorted(set(components)):
            keep = components != component
            remaining = labels[keep]
            deleted = mean_policy_difference(remaining, unmatched[:, keep], matched[:, keep], ids[keep], metric)
            exhaustive = metric != "AP" and 0 < len(remaining) <= int(metric[2:])
            rows.append({"metric": metric, "omitted_component70": component,
                         "n_removed": int((~keep).sum()), "n_removed_positive": int(labels[~keep].sum()),
                         "n_removed_negative": int((~keep).sum() - labels[~keep].sum()),
                         "n_remaining": len(remaining), "n_remaining_positive": int(remaining.sum()),
                         "n_remaining_negative": int(len(remaining) - remaining.sum()),
                         "n_remaining_components": len(set(components[keep])),
                         "full_mean": full, "deleted_mean": deleted, "change_from_full": deleted - full,
                         "strict_sign_flip": bool(np.isfinite(full) and np.isfinite(deleted) and full * deleted < 0),
                         "is_exhaustive": exhaustive,
                         "ranking_comparison_informative": bool(np.isfinite(deleted) and not exhaustive and len(np.unique(remaining)) == 2),
                         "n_defined_pairs": 10 if np.isfinite(deleted) else 0})
    return rows


def replay_micromolar(root: Path, output: Path) -> dict:
    directory = root / "data/public/micromolar"
    measurements = pd.read_csv(directory / "measurements.csv")
    cohorts = pd.read_csv(directory / "cohorts.csv")
    inventory = pd.read_csv(directory / "primary_endpoint_inventory.csv")
    if inventory.duplicated(ASSAY_KEYS).any() or len(inventory) != 29:
        raise ValueError("The complete 29-endpoint primary inventory is required")
    released = inventory.loc[boolean(inventory.record_level_replay)]
    if set(released.study_id) != {"AmpDiffusion2025", "apex_2024", "hydramp_2023"}:
        raise ValueError("Unexpected record-level source license inventory")
    if len(released) != 20 or set(map(tuple, measurements[ASSAY_KEYS].drop_duplicates().to_numpy())) != set(map(tuple, released[ASSAY_KEYS].to_numpy())):
        raise ValueError("Released assay inventory differs from source measurements")
    members = micromolar_members(measurements, cohorts)
    expected_members = pd.read_csv(directory / "endpoint_membership.csv")
    errors = [compare_frames(members, expected_members, ASSAY_KEYS + ["measurement_id"], ["label", "included", "eligible"])]
    included = members.loc[boolean(members.included)]
    errors.append(compare_frames(included, expected_members.loc[boolean(expected_members.included)],
                                 ASSAY_KEYS + ["measurement_id", "sequence_id", "sequence_sha256"], ["component70"]))
    predictions = pd.read_csv(directory / "probabilities.csv").rename(columns={"sequence_sha256": "identity"})
    validate_predictions(predictions, set(cohorts.sequence_sha256))
    identities = predictions[["sequence_id", "identity"]].drop_duplicates()
    if (identities.sequence_id.duplicated().any() or identities.identity.duplicated().any()
            or set(map(tuple, identities.to_numpy())) != set(map(tuple, cohorts[["sequence_id", "sequence_sha256"]].to_numpy()))):
        raise ValueError("Score identifiers differ from frozen cohort identities")
    lookup = {(seed, policy, model): frame.set_index("identity").probability
              for (seed, policy, model), frame in predictions.groupby(["replicate_seed", "policy", "model"])}
    rows, contrast_rows, screen_rows, deletion_rows, count_rows = [], [], [], [], []
    for key, endpoint in members.groupby(ASSAY_KEYS, sort=True):
        identity = dict(zip(ASSAY_KEYS, key))
        frame = endpoint.loc[boolean(endpoint.included)].sort_values("sequence_id")
        if frame.sequence_id.duplicated().any():
            raise ValueError("Duplicate peptide within a distinct assay endpoint")
        labels = frame.label.to_numpy(dtype=int)
        ids, components = frame.sequence_id.to_numpy(), frame.component70.to_numpy(dtype=int)
        counts = {"n": len(labels), "n_positive": int(labels.sum()), "n_negative": int(len(labels) - labels.sum())}
        count_rows.append({**identity, **counts, "n_components": len(set(components))})
        scores = {}
        for model in MODELS:
            for policy in POLICIES:
                for seed in SEEDS:
                    probabilities = frame.sequence_sha256.map(lookup[(seed, policy, model)]).to_numpy(dtype=float)
                    if not np.isfinite(probabilities).all():
                        raise ValueError("Failed public score/measurement join")
                    scores[(model, policy, seed)] = probabilities
                    defined = len(np.unique(labels)) == 2
                    rows.append({**identity, **counts, "model": model, "policy": policy, "replicate_seed": seed,
                                 "AP": average_precision_score(labels, probabilities) if defined else np.nan,
                                 "AUROC": roc_auc_score(labels, probabilities) if defined else np.nan})
        for seed in SEEDS:
            for k in (10, 20):
                u = rank_precision(labels, scores[("ESM_LR", "original_unmatched", seed)], ids, k)
                m = rank_precision(labels, scores[("ESM_LR", "fully_matched", seed)], ids, k)
                screen_rows.append({**identity, **counts, "replicate_seed": seed, "requested_k": k,
                                    "effective_k": min(k, len(labels)), "n_lt_k": len(labels) < k,
                                    "is_exhaustive": 0 < len(labels) <= k,
                                    "original_p_at_k": u, "fully_matched_p_at_k": m, "difference": m - u})
        unmatched = np.array([scores[("ESM_LR", "original_unmatched", seed)] for seed in SEEDS])
        matched = np.array([scores[("ESM_LR", "fully_matched", seed)] for seed in SEEDS])
        deletion_rows.extend({**identity, **row} for row in public_component_deletions(labels, unmatched, matched, ids, components))
    metrics = pd.DataFrame(rows)
    for key, frame in metrics.groupby(ASSAY_KEYS + ["model"]):
        for metric in ("AP", "AUROC"):
            pivot = frame.pivot(index="replicate_seed", columns="policy", values=metric)
            differences = pivot.fully_matched - pivot.original_unmatched
            mean = float(differences.mean()) if differences.notna().all() else np.nan
            contrast_rows.append({**dict(zip(ASSAY_KEYS + ["model"], key)), "metric": metric, "mean": mean})
    contrasts, screening, deletions = pd.DataFrame(contrast_rows), pd.DataFrame(screen_rows), pd.DataFrame(deletion_rows)
    errors.append(compare_frames(pd.DataFrame(count_rows), released, ASSAY_KEYS, ["n", "n_positive", "n_negative", "n_components"]))
    errors.append(compare_frames(metrics, pd.read_csv(directory / "expected_metrics.csv"),
                                 ASSAY_KEYS + ["model", "policy", "replicate_seed"], ["n", "n_positive", "n_negative", "AP", "AUROC"]))
    errors.append(compare_frames(contrasts, pd.read_csv(directory / "expected_contrasts.csv"), ASSAY_KEYS + ["model", "metric"], ["mean"]))
    errors.append(compare_frames(screening, pd.read_csv(directory / "expected_screening.csv"), ASSAY_KEYS + ["replicate_seed", "requested_k"],
                                 ["n", "n_positive", "n_negative", "effective_k", "n_lt_k", "is_exhaustive", "original_p_at_k", "fully_matched_p_at_k", "difference"]))
    errors.append(compare_frames(deletions, pd.read_csv(directory / "expected_component_deletions.csv"),
                                 ASSAY_KEYS + ["metric", "omitted_component70"], [c for c in deletions if c not in ASSAY_KEYS + ["metric", "omitted_component70"]]))
    output.mkdir(parents=True, exist_ok=True)
    for name, table in [("metrics", metrics), ("contrasts", contrasts), ("screening", screening), ("component_deletions", deletions)]:
        table.to_csv(output / f"micromolar_{name}.csv", index=False)
    return {"dataset": "micromolar", "status": "verified", "primary_inventory_endpoints": len(inventory),
            "record_level_replayed_endpoints": len(released), "defined_AP_endpoints": sum(row["n_positive"] > 0 and row["n_negative"] > 0 for row in count_rows),
            "source_cells_checked": len(members), "metric_rows_recomputed": len(metrics), "paired_contrasts_recomputed": len(contrasts),
            "screening_rows_recomputed": len(screening), "component_deletion_rows_recomputed": len(deletions),
            "largest_absolute_difference": max(errors), "labels_recomputed_from_native_MIC": True,
            "uncertainty_intervals_recomputed": False, "model_fits_recomputed": False, "alignment_cohorts_recomputed": False}


def validate_reuse_predictions(predictions: pd.DataFrame, identities: set[str]) -> None:
    required = {(condition, seed) for condition in REUSE_CONDITIONS for seed in SEEDS}
    groups = predictions.groupby(["condition", "replicate_seed"])
    if set(groups.groups) != required or predictions.duplicated(["sequence_sha256", "condition", "replicate_seed"]).any():
        raise ValueError("Reuse replay requires exactly fifty complete fitted prediction groups")
    scores = predictions.probability.to_numpy(dtype=float)
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Invalid reuse probability")
    if any(set(frame.sequence_sha256) != identities for _, frame in groups):
        raise ValueError("Missing or unexpected reuse score identity")


def replay_reuse(root: Path, output: Path) -> dict:
    """Replay the separately fitted diagnostic with its own frozen cohorts/ties."""
    directory = root / "data/public/reuse_control"
    measurements = pd.read_csv(root / "data/public/micromolar/measurements.csv")
    cohorts = pd.read_csv(directory / "cohorts.csv")
    if (cohorts.sequence_sort_rank.isna().any() or cohorts.sequence_sort_rank.duplicated().any()
            or not np.equal(cohorts.sequence_sort_rank, np.floor(cohorts.sequence_sort_rank)).all()):
        raise ValueError("Unique frozen integer sequence-sort ranks are required")
    members = micromolar_members(measurements, cohorts)
    selected = members.loc[boolean(members.included)]
    expected_members = pd.read_csv(directory / "endpoint_membership.csv")
    errors = [compare_frames(selected, expected_members,
                            ASSAY_KEYS + ["measurement_id", "sequence_sha256", "sequence_id"], ["label", "component70"])]
    predictions = pd.read_csv(directory / "probabilities.csv")
    validate_reuse_predictions(predictions, set(cohorts.sequence_sha256))
    lookup = {(condition, seed): frame.set_index("sequence_sha256").probability
              for (condition, seed), frame in predictions.groupby(["condition", "replicate_seed"])}
    rows, stability = [], []
    for key, endpoint in members.groupby(ASSAY_KEYS, sort=True):
        identity = dict(zip(ASSAY_KEYS, key))
        frame = endpoint.loc[boolean(endpoint.included)].sort_values("sequence_sort_rank")
        if frame.sequence_sha256.duplicated().any():
            raise ValueError("Duplicate reuse peptide within endpoint")
        labels = frame.label.to_numpy(dtype=int)
        order_key = frame.sequence_sort_rank.to_numpy(dtype=int)
        counts = {"n": len(labels), "n_positive": int(labels.sum()), "n_negative": int(len(labels) - labels.sum()),
                  "n_components": int(frame.component70.nunique())}
        for condition in REUSE_CONDITIONS:
            ranks = {}
            for seed in SEEDS:
                scores = frame.sequence_sha256.map(lookup[condition, seed]).to_numpy(dtype=float)
                if not np.isfinite(scores).all():
                    raise ValueError("Failed reuse score/measurement join")
                order = np.lexsort((order_key, -scores))
                ranks[seed] = (scores, order)
                row = {**identity, **counts, "condition": condition, "replicate_seed": seed,
                       "AP": average_precision_score(labels, scores) if len(np.unique(labels)) == 2 else np.nan}
                for k in (10, 20):
                    # Unlike the original screening analysis, this frozen protocol
                    # declares P@k unavailable if fewer than k candidates remain.
                    row[f"P_at_{k}"] = float(labels[order[:k]].mean()) if len(labels) >= k else np.nan
                    row[f"budget_{k}_ranking_informative"] = len(labels) > k and len(np.unique(labels)) == 2
                rows.append(row)
            for left, right in combinations(SEEDS, 2):
                a, a_order = ranks[left]
                b, b_order = ranks[right]
                row = {**identity, **counts, "condition": condition, "left": left, "right": right,
                       "Spearman": float(spearmanr(a, b).statistic) if len(labels) > 1 and len(set(a)) > 1 and len(set(b)) > 1 else np.nan}
                for k in (10, 20):
                    a_set, b_set = set(a_order[:k]), set(b_order[:k])
                    row[f"Jaccard_{k}"] = len(a_set & b_set) / len(a_set | b_set) if len(labels) > k else np.nan
                stability.append(row)
    metrics, stability = pd.DataFrame(rows), pd.DataFrame(stability)
    summaries = []
    for key, frame in metrics.groupby(ASSAY_KEYS + ["condition"]):
        reference = metrics.loc[metrics.condition.eq("original_unmatched")]
        for column, value in zip(ASSAY_KEYS, key[:-1]):
            reference = reference.loc[reference[column].eq(value)]
        reference = reference.set_index("replicate_seed")
        current = frame.set_index("replicate_seed")
        row = dict(zip(ASSAY_KEYS + ["condition"], key))
        for metric in ("AP", "P_at_10", "P_at_20"):
            values = current[metric]
            differences = values - reference[metric]
            row[f"mean_{metric}"] = float(values.mean()) if values.notna().all() else np.nan
            row[f"mean_delta_{metric}"] = float(differences.mean()) if differences.notna().all() else np.nan
        summaries.append(row)
    summary = pd.DataFrame(summaries)
    metric_values = ["n", "n_positive", "n_negative", "n_components", "AP", "P_at_10", "P_at_20",
                     "budget_10_ranking_informative", "budget_20_ranking_informative"]
    errors.append(compare_frames(metrics, pd.read_csv(directory / "expected_per_construction.csv"),
                                 ASSAY_KEYS + ["condition", "replicate_seed"], metric_values))
    errors.append(compare_frames(summary, pd.read_csv(directory / "expected_endpoint_summary.csv"),
                                 ASSAY_KEYS + ["condition"], [c for c in summary if c.startswith("mean_")]))
    errors.append(compare_frames(stability, pd.read_csv(directory / "expected_stability_pairs.csv"),
                                 ASSAY_KEYS + ["condition", "left", "right"], ["n", "Spearman", "Jaccard_10", "Jaccard_20"]))
    output.mkdir(parents=True, exist_ok=True)
    for name, table in [("metrics", metrics), ("contrasts", summary), ("stability", stability)]:
        table.to_csv(output / f"reuse_{name}.csv", index=False)
    return {"dataset": "reuse_control", "status": "verified", "metric_rows_recomputed": len(metrics),
            "condition_summaries_recomputed": len(summary), "stability_pairs_recomputed": len(stability),
            "largest_absolute_difference": max(errors), "frozen_models": 50,
            "tie_order": "published ordinal preserves original sequence lexicographic order without disclosing sequences",
            "labels_recomputed_from_native_MIC": True, "model_fits_recomputed": False, "alignment_cohorts_recomputed": False,
            "incidence_mapping_recomputed": False, "uncertainty_intervals_recomputed": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "replay_output")
    args = parser.parse_args()
    verified_files = verify_inventory(ROOT)
    datasets = json.loads((ROOT / "metadata/public_datasets.json").read_text(encoding="utf-8"))["datasets"]
    if not datasets:
        raise ValueError("No released replay datasets")
    results = [replay_dataset(ROOT, dataset, args.output) for dataset in datasets]
    receipt = {"status": "verified", "public_files_verified": verified_files, "datasets": results,
               "scope": "Independent arithmetic replay of released saved predictions, not independent biological replication or fresh training"}
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
