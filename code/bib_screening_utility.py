"""Fixed-budget screening utility and candidate stability for frozen AMP models."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
import tempfile
from importlib.metadata import version as package_version
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import bib_assay_transfer as assay
import bib_background_assay_transfer as repeated
from bib_benchmark import digest, write_csv, write_json


ROOT = assay.ROOT
SOURCE = repeated.OUTPUT
OUTPUT = Path("results/bib_revision/screening_utility_20261011")
GENERATED = Path("paper/bib_revision/generated_screening")
REQUIREMENTS = Path("code/requirements-bib-screening-utility.txt")
POLICIES = ("original_unmatched", "fully_matched")
MODEL = "ESM_LR"
THRESHOLD = 32.0
FILTER = "sequence70_disjoint"
BUDGETS = (10, 20)
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 42
ENDPOINT_KEYS = repeated.ENDPOINT_KEYS
STABILITY_KEYS = ["study_id", "assay_id", "cohort_signature"]
TABLE_NAMES = (
    "per_construction",
    "screening_summary",
    "candidate_selections",
    "candidate_pairwise_jaccard",
    "candidate_stability_summary",
    "rank_pairwise_spearman",
    "rank_stability_summary",
)
RESULT_FILENAMES = frozenset(
    {*(f"{name}.csv" for name in TABLE_NAMES), "verification.json"}
)
GENERATED_FILENAMES = frozenset({"screening_utility.tex", "candidate_stability.tex"})
PRIMARY_SPECIES = tuple(sorted(assay.PRIMARY_SPECIES))
RUNTIME_VERSION_KEYS = ("python", "numpy", "pandas", "scipy")


def runtime_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": str(np.__version__),
        "pandas": str(pd.__version__),
        "scipy": package_version("scipy"),
    }


def pinned_runtime_versions(root: Path) -> dict[str, str]:
    versions: dict[str, str] = {}
    for raw_line in (root / REQUIREMENTS).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.lower().startswith("# python=="):
            line = line[2:]
        elif line.startswith("#"):
            continue
        if line.count("==") != 1:
            raise ValueError("Screening replay requirements must use exact == pins")
        package, pinned = (part.strip() for part in line.split("==", maxsplit=1))
        package = package.lower()
        if package in versions or not package or not pinned:
            raise ValueError("Screening replay requirements contain an invalid pin")
        versions[package] = pinned
    if set(versions) != set(RUNTIME_VERSION_KEYS):
        raise ValueError("Screening replay requirements have an unexpected inventory")
    return {name: versions[name] for name in RUNTIME_VERSION_KEYS}


def runtime_version_drift(
    expected: dict[str, str], observed: dict[str, str]
) -> dict[str, dict[str, str | None]]:
    return {
        name: {"expected": expected[name], "observed": observed.get(name)}
        for name in expected
        if observed.get(name) != expected[name]
    }


def _optional_float(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def precision_at_k(
    labels: np.ndarray,
    probability: np.ndarray,
    sequence_ids: np.ndarray,
    requested_k: int,
    weights: np.ndarray | None = None,
) -> dict:
    """Compute deterministic weighted precision at an effective fixed budget."""
    labels = np.asarray(labels)
    probability = np.asarray(probability, dtype=float)
    sequence_ids = np.asarray(sequence_ids, dtype=str)
    if (
        labels.ndim != 1
        or probability.shape != labels.shape
        or sequence_ids.shape != labels.shape
    ):
        raise ValueError("Precision inputs must be aligned one-dimensional arrays")
    if (
        requested_k <= 0
        or not np.isin(labels, [0, 1]).all()
        or not np.isfinite(probability).all()
    ):
        raise ValueError(
            "Precision inputs require a positive budget, binary labels and finite scores"
        )
    if len(np.unique(sequence_ids)) != len(sequence_ids):
        raise ValueError("Precision inputs require unique sequence identifiers")
    if weights is None:
        weights = np.ones(len(labels), dtype=np.int64)
    weights = np.asarray(weights)
    if (
        weights.shape != labels.shape
        or not np.issubdtype(weights.dtype, np.integer)
        or (weights < 0).any()
    ):
        raise ValueError("Precision weights must be aligned nonnegative integers")
    sample_size = int(weights.sum())
    effective_k = min(requested_k, sample_size)
    n_positive = int(np.dot(weights, labels))
    prevalence = n_positive / sample_size if sample_size else np.nan
    ceiling = min(n_positive, effective_k) / effective_k if effective_k else np.nan
    if not effective_k:
        return {
            "requested_k": requested_k,
            "effective_k": 0,
            "n_lt_k": True,
            "is_exhaustive": False,
            "sample_size": 0,
            "n_positive": 0,
            "prevalence": np.nan,
            "ceiling_precision": np.nan,
            "precision": np.nan,
            "selected_positive": 0,
            "selected_ids": tuple(),
            "boundary_probability": np.nan,
            "boundary_tie_count": 0,
            "boundary_tie_crosses_cutoff": False,
            "undefined_reason": "empty_endpoint",
        }

    order = np.lexsort((sequence_ids, -probability))
    selected_positive = 0
    consumed = 0
    selected_ids: list[str] = []
    boundary_index = None
    for index in order:
        take = min(int(weights[index]), effective_k - consumed)
        if take:
            selected_positive += take * int(labels[index])
            consumed += take
            selected_ids.append(str(sequence_ids[index]))
            boundary_index = int(index)
        if consumed == effective_k:
            break
    if consumed != effective_k or boundary_index is None:
        raise ValueError("Failed to consume the requested effective screening budget")
    boundary = probability[boundary_index]
    greater_weight = int(weights[probability > boundary].sum())
    tied_weight = int(weights[probability == boundary].sum())
    return {
        "requested_k": requested_k,
        "effective_k": effective_k,
        "n_lt_k": sample_size < requested_k,
        "is_exhaustive": effective_k == sample_size,
        "sample_size": sample_size,
        "n_positive": n_positive,
        "prevalence": float(prevalence),
        "ceiling_precision": float(ceiling),
        "precision": selected_positive / effective_k,
        "selected_positive": selected_positive,
        "selected_ids": tuple(selected_ids),
        "boundary_probability": float(boundary),
        "boundary_tie_count": int((probability == boundary).sum()),
        "boundary_tie_crosses_cutoff": greater_weight
        < effective_k
        < greater_weight + tied_weight,
        "undefined_reason": None,
    }


def component_bootstrap_weights(
    components: np.ndarray,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> np.ndarray:
    """Draw sequence-component multiplicities and assign one weight per member."""
    components = np.asarray(components)
    if components.ndim != 1 or pd.isna(components).any() or replicates < 0:
        raise ValueError(
            "Component bootstrap requires observed one-dimensional component labels"
        )
    unique, inverse = np.unique(components, return_inverse=True)
    if not len(unique):
        return np.zeros((replicates, 0), dtype=np.int64)
    rng = np.random.default_rng(seed)
    multiplicities: np.ndarray = np.zeros((replicates, len(unique)), dtype=np.int64)
    for draw in range(replicates):
        sampled = rng.choice(len(unique), size=len(unique), replace=True)
        multiplicities[draw] = np.bincount(sampled, minlength=len(unique))
    return multiplicities[:, inverse]


def mean_paired_screening_contrast(
    labels: np.ndarray,
    sequence_ids: np.ndarray,
    unmatched: np.ndarray,
    matched: np.ndarray,
    components: np.ndarray,
    requested_k: int,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Summarize ten paired P@k contrasts with an external-component interval."""
    labels = np.asarray(labels)
    sequence_ids = np.asarray(sequence_ids, dtype=str)
    unmatched = np.asarray(unmatched, dtype=float)
    matched = np.asarray(matched, dtype=float)
    components = np.asarray(components)
    expected_shape = (len(repeated.SEEDS), len(labels))
    if (
        unmatched.shape != expected_shape
        or matched.shape != expected_shape
        or sequence_ids.shape != labels.shape
        or components.shape != labels.shape
        or pd.isna(components).any()
        or not np.isfinite(unmatched).all()
        or not np.isfinite(matched).all()
    ):
        raise ValueError(
            "Exactly ten aligned fitted pairs and observed components are required"
        )

    points = []
    for original, full in zip(unmatched, matched):
        original_score = precision_at_k(labels, original, sequence_ids, requested_k)[
            "precision"
        ]
        full_score = precision_at_k(labels, full, sequence_ids, requested_k)[
            "precision"
        ]
        points.append(full_score - original_score)
    point_values = np.asarray(points, dtype=float)
    finite = np.isfinite(point_values)
    positive = int(labels.sum())
    negative = int(len(labels) - positive)
    unique_components = np.unique(components)
    inference_undefined = (
        None if positive and negative else "fewer_than_two_observed_classes"
    )
    interval_reason = (
        "empty_endpoint"
        if not len(labels)
        else (
            "fewer_than_two_observed_classes"
            if inference_undefined
            else (
                "fewer_than_five_observed_members_per_class"
                if min(positive, negative) < 5
                else (
                    "fewer_than_five_sequence_components"
                    if len(unique_components) < 5
                    else None
                )
            )
        )
    )
    sampled: list[float] = []
    if interval_reason is None:
        for weights in component_bootstrap_weights(components, replicates, seed):
            differences = []
            for original, full in zip(unmatched, matched):
                original_score = precision_at_k(
                    labels, original, sequence_ids, requested_k, weights
                )["precision"]
                full_score = precision_at_k(
                    labels, full, sequence_ids, requested_k, weights
                )["precision"]
                differences.append(full_score - original_score)
            sampled.append(float(np.mean(differences)))
    limits = np.percentile(sampled, [2.5, 97.5]) if sampled else [np.nan, np.nan]
    effective_k = min(requested_k, len(labels))
    prevalence = positive / len(labels) if len(labels) else np.nan
    ceiling = min(positive, effective_k) / effective_k if effective_k else np.nan
    return {
        "metric": f"P_at_{requested_k}",
        "contrast": "fully_matched_minus_original_unmatched",
        "requested_k": requested_k,
        "effective_k": effective_k,
        "n_lt_k": len(labels) < requested_k,
        "is_exhaustive": bool(len(labels) and effective_k == len(labels)),
        "n_fitted_pairs": len(repeated.SEEDS),
        "n_defined_pairs": int(finite.sum()),
        "mean": (
            _optional_float(point_values.mean())
            if finite.all() and len(point_values)
            else None
        ),
        "median": (
            _optional_float(np.median(point_values))
            if finite.all() and len(point_values)
            else None
        ),
        "minimum": (
            _optional_float(point_values.min())
            if finite.all() and len(point_values)
            else None
        ),
        "maximum": (
            _optional_float(point_values.max())
            if finite.all() and len(point_values)
            else None
        ),
        "n_positive_contrasts": int((point_values[finite] > 0).sum()),
        "n_negative_contrasts": int((point_values[finite] < 0).sum()),
        "n_zero_contrasts": int((point_values[finite] == 0).sum()),
        "n": len(labels),
        "n_positive": positive,
        "n_negative": negative,
        "prevalence": _optional_float(prevalence),
        "ceiling_precision": _optional_float(ceiling),
        "n_components": len(unique_components),
        "lower95": _optional_float(limits[0]),
        "upper95": _optional_float(limits[1]),
        "valid_resamples": len(sampled),
        "requested_resamples": replicates,
        "seed": seed,
        "undefined_reason": "empty_endpoint" if not len(labels) else None,
        "inference_undefined_reason": inference_undefined,
        "interval_reason": interval_reason
        or (None if sampled else "no_component_resamples_requested"),
        "uncertainty_scope": (
            "external_sequence70_component_sampling_including_one_class_resamples_"
            "conditional_on_ten_fitted_constructions_and_selected_study"
        ),
    }


def candidate_stability(
    selected: dict[int, tuple[str, ...]],
) -> tuple[pd.DataFrame, dict]:
    """Compute all 45 pairwise Jaccard values across ten constructions."""
    if set(selected) != set(repeated.SEEDS):
        raise ValueError("Candidate stability requires the complete ten-seed grid")
    rows = []
    for left, right in itertools.combinations(repeated.SEEDS, 2):
        left_set, right_set = set(selected[left]), set(selected[right])
        union = left_set | right_set
        rows.append(
            {
                "left_seed": left,
                "right_seed": right,
                "jaccard": len(left_set & right_set) / len(union) if union else np.nan,
                "intersection_size": len(left_set & right_set),
                "union_size": len(union),
                "undefined_reason": None if union else "empty_endpoint",
            }
        )
    values = np.asarray([row["jaccard"] for row in rows], dtype=float)
    finite = values[np.isfinite(values)]
    summary = {
        "expected_pair_count": 45,
        "n_defined_pairs": len(finite),
        "mean_jaccard": _optional_float(finite.mean()) if len(finite) else None,
        "median_jaccard": _optional_float(np.median(finite)) if len(finite) else None,
        "minimum_jaccard": _optional_float(finite.min()) if len(finite) else None,
        "maximum_jaccard": _optional_float(finite.max()) if len(finite) else None,
        "undefined_reason": None if len(finite) else "empty_endpoint",
        "selection_rule": "probability_descending_then_sequence_id_ascending",
    }
    return pd.DataFrame(rows), summary


def rank_stability(probabilities: dict[int, np.ndarray]) -> tuple[pd.DataFrame, dict]:
    """Compute tie-aware Spearman correlations on each endpoint's common cohort."""
    if set(probabilities) != set(repeated.SEEDS):
        raise ValueError("Rank stability requires the complete ten-seed grid")
    lengths = {len(values) for values in probabilities.values()}
    if len(lengths) != 1:
        raise ValueError(
            "Rank stability requires an identical cohort across constructions"
        )
    rows = []
    for left, right in itertools.combinations(repeated.SEEDS, 2):
        left_scores, right_scores = probabilities[left], probabilities[right]
        reason = (
            "fewer_than_three_observations"
            if len(left_scores) < 3
            else (
                "constant_probability_vector"
                if np.unique(left_scores).size < 2 or np.unique(right_scores).size < 2
                else None
            )
        )
        value = (
            np.nan if reason else float(spearmanr(left_scores, right_scores).statistic)
        )
        rows.append(
            {
                "left_seed": left,
                "right_seed": right,
                "spearman": value,
                "n_common": len(left_scores),
                "undefined_reason": reason,
            }
        )
    values = np.asarray([row["spearman"] for row in rows], dtype=float)
    finite = values[np.isfinite(values)]
    summary = {
        "expected_pair_count": 45,
        "n_defined_pairs": len(finite),
        "mean_spearman": _optional_float(finite.mean()) if len(finite) else None,
        "median_spearman": _optional_float(np.median(finite)) if len(finite) else None,
        "minimum_spearman": _optional_float(finite.min()) if len(finite) else None,
        "maximum_spearman": _optional_float(finite.max()) if len(finite) else None,
        "undefined_reason": None if len(finite) else rows[0]["undefined_reason"],
        "scope": "pairwise_tie_aware_spearman_over_the_identical_filtered_endpoint_cohort",
    }
    return pd.DataFrame(rows), summary


def primary_memberships(frame: pd.DataFrame) -> pd.DataFrame:
    selected = frame.loc[
        frame.threshold_uM.eq(THRESHOLD)
        & frame["filter"].eq(FILTER)
        & frame.species.isin(PRIMARY_SPECIES)
    ].copy()
    if selected.empty:
        raise ValueError("Primary source-resolved membership inventory is empty")
    keys = ENDPOINT_KEYS + ["threshold_uM", "filter"]
    if selected.duplicated(keys + ["measurement_id"]).any():
        raise ValueError("Primary endpoint membership contains duplicated measurements")
    selected["included"] = selected.included.astype(bool)
    included = selected.loc[selected.included]
    if (
        included.sequence_id.isna().any()
        or included.component70.isna().any()
        or included.label.isna().any()
        or not included.label.isin([0, 1]).all()
        or included.duplicated(keys + ["sequence_id"]).any()
    ):
        raise ValueError(
            "Primary endpoint cohorts have missing, invalid or duplicated included sequences"
        )
    return selected


def primary_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    selected = frame.loc[frame.model.eq(MODEL) & frame.policy.isin(POLICIES)].copy()
    expected = {(seed, policy) for seed in repeated.SEEDS for policy in POLICIES}
    observed = set(
        selected[["replicate_seed", "policy"]].itertuples(index=False, name=None)
    )
    if (
        observed != expected
        or selected.duplicated(["replicate_seed", "policy", "sequence_id"]).any()
    ):
        raise ValueError(
            "Primary predictions lack the complete distinct ten-seed policy grid"
        )
    return selected


def cohort_signature(sequence_ids: np.ndarray) -> str:
    """Return a stable identity for a sorted set of unique sequence IDs."""
    values = np.asarray(sequence_ids, dtype=str)
    if values.ndim != 1 or len(np.unique(values)) != len(values):
        raise ValueError(
            "Cohort signatures require unique one-dimensional sequence IDs"
        )
    payload = json.dumps(sorted(values.tolist()), separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cohort_scores(
    cohort: pd.DataFrame,
    prediction_index: dict[tuple[int, str], pd.DataFrame],
) -> dict[tuple[int, str], np.ndarray]:
    score_arrays: dict[tuple[int, str], np.ndarray] = {}
    for seed in repeated.SEEDS:
        for policy in POLICIES:
            joined = cohort.merge(
                prediction_index[(seed, policy)].reset_index(),
                on=["sequence_id", "sequence"],
                how="left",
                validate="one_to_one",
            )
            scores = joined.probability.to_numpy(dtype=float)
            if len(joined) != len(cohort) or not np.isfinite(scores).all():
                raise ValueError(
                    "Primary endpoint is missing a frozen-model prediction"
                )
            score_arrays[(seed, policy)] = scores
    return score_arrays


def analyze(
    memberships: pd.DataFrame, predictions: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    memberships = primary_memberships(memberships)
    predictions = primary_predictions(predictions)
    prediction_index = {
        (seed, policy): part.set_index("sequence_id")[["sequence", "probability"]]
        for (seed, policy), part in predictions.groupby(
            ["replicate_seed", "policy"], sort=True
        )
    }
    endpoint_inventory = (
        memberships[ENDPOINT_KEYS].drop_duplicates().sort_values(ENDPOINT_KEYS)
    )
    endpoint_records: list[tuple[dict[str, Any], pd.DataFrame, str]] = []
    for endpoint_values in endpoint_inventory.itertuples(index=False, name=None):
        descriptor = dict(zip(ENDPOINT_KEYS, endpoint_values))
        member = memberships.copy()
        for field, value in descriptor.items():
            member = member.loc[member[field].eq(value)]
        cohort = member.loc[
            member.included, ["sequence_id", "sequence", "label", "component70"]
        ].copy()
        cohort = cohort.sort_values("sequence_id").reset_index(drop=True)
        signature = cohort_signature(cohort.sequence_id.to_numpy(dtype=str))
        endpoint_records.append((descriptor, cohort, signature))

    per_construction: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    selections: list[dict[str, Any]] = []
    jaccard_rows, jaccard_summaries = [], []
    rank_rows, rank_summaries = [], []

    for descriptor, cohort, _ in endpoint_records:
        labels = cohort.label.to_numpy(dtype=int)
        sequence_ids = cohort.sequence_id.to_numpy(dtype=str)
        score_arrays = _cohort_scores(cohort, prediction_index)
        unmatched = np.vstack(
            [score_arrays[(seed, "original_unmatched")] for seed in repeated.SEEDS]
        )
        matched = np.vstack(
            [score_arrays[(seed, "fully_matched")] for seed in repeated.SEEDS]
        )
        for budget in BUDGETS:
            summaries.append(
                {
                    **descriptor,
                    "threshold_uM": THRESHOLD,
                    "filter": FILTER,
                    "model": MODEL,
                    **mean_paired_screening_contrast(
                        labels,
                        sequence_ids,
                        unmatched,
                        matched,
                        cohort.component70.to_numpy(),
                        budget,
                    ),
                }
            )
            for seed_index, seed in enumerate(repeated.SEEDS):
                policy_scores: dict[str, dict[str, Any]] = {}
                for policy, matrix in (
                    ("original_unmatched", unmatched),
                    ("fully_matched", matched),
                ):
                    score = precision_at_k(
                        labels, matrix[seed_index], sequence_ids, budget
                    )
                    policy_scores[policy] = score
                original, full = (
                    policy_scores["original_unmatched"],
                    policy_scores["fully_matched"],
                )
                per_construction.append(
                    {
                        **descriptor,
                        "threshold_uM": THRESHOLD,
                        "filter": FILTER,
                        "model": MODEL,
                        "replicate_seed": seed,
                        "requested_k": budget,
                        "effective_k": original["effective_k"],
                        "n_lt_k": original["n_lt_k"],
                        "is_exhaustive": original["is_exhaustive"],
                        "n": len(labels),
                        "n_positive": int(labels.sum()),
                        "n_negative": int(len(labels) - labels.sum()),
                        "prevalence": _optional_float(original["prevalence"]),
                        "ceiling_precision": _optional_float(
                            original["ceiling_precision"]
                        ),
                        "original_p_at_k": _optional_float(original["precision"]),
                        "fully_matched_p_at_k": _optional_float(full["precision"]),
                        "difference": _optional_float(
                            full["precision"] - original["precision"]
                        ),
                        "original_selected_positive": original["selected_positive"],
                        "fully_matched_selected_positive": full["selected_positive"],
                        "original_boundary_tie_count": original["boundary_tie_count"],
                        "fully_matched_boundary_tie_count": full["boundary_tie_count"],
                        "original_boundary_tie_crosses_cutoff": original[
                            "boundary_tie_crosses_cutoff"
                        ],
                        "fully_matched_boundary_tie_crosses_cutoff": full[
                            "boundary_tie_crosses_cutoff"
                        ],
                        "undefined_reason": original["undefined_reason"],
                        "inference_undefined_reason": (
                            None
                            if labels.sum() and labels.sum() < len(labels)
                            else "fewer_than_two_observed_classes"
                        ),
                        "selection_rule": (
                            "probability_descending_then_sequence_id_ascending"
                        ),
                    }
                )

    cohort_groups: dict[
        tuple[str, str, str], list[tuple[dict[str, Any], pd.DataFrame]]
    ] = {}
    for descriptor, cohort, signature in endpoint_records:
        if cohort.empty:
            continue
        key = (str(descriptor["study_id"]), str(descriptor["assay_id"]), signature)
        cohort_groups.setdefault(key, []).append((descriptor, cohort))

    for (study_id, assay_id, signature), endpoints in sorted(cohort_groups.items()):
        cohort = endpoints[0][1]
        reference = cohort[["sequence_id", "sequence"]].reset_index(drop=True)
        for _, candidate in endpoints[1:]:
            if (
                not candidate[["sequence_id", "sequence"]]
                .reset_index(drop=True)
                .equals(reference)
            ):
                raise ValueError("A cohort signature maps to inconsistent sequences")
        n_two_class = sum(
            bool(part.label.sum() and part.label.sum() < len(part))
            for _, part in endpoints
        )
        metadata = {
            "study_id": study_id,
            "assay_id": assay_id,
            "cohort_signature": signature,
            "n_endpoints_represented": len(endpoints),
            "n_two_class_endpoints": n_two_class,
            "species": " | ".join(
                sorted({str(descriptor["species"]) for descriptor, _ in endpoints})
            ),
            "strains": " | ".join(
                sorted({str(descriptor["strain"]) for descriptor, _ in endpoints})
            ),
            "threshold_uM": THRESHOLD,
            "filter": FILTER,
            "model": MODEL,
            "n": len(cohort),
        }
        sequence_ids = cohort.sequence_id.to_numpy(dtype=str)
        labels = cohort.label.to_numpy(dtype=int)
        score_arrays = _cohort_scores(cohort, prediction_index)
        for budget in BUDGETS:
            policy_selections: dict[str, dict[int, tuple[str, ...]]] = {
                policy: {} for policy in POLICIES
            }
            for seed_index, seed in enumerate(repeated.SEEDS):
                for policy in POLICIES:
                    scores = score_arrays[(seed, policy)]
                    score = precision_at_k(labels, scores, sequence_ids, budget)
                    policy_selections[policy][seed] = score["selected_ids"]
                    order = np.lexsort((sequence_ids, -scores))
                    selected_set = set(score["selected_ids"])
                    ranked_indices = (
                        index for index in order if sequence_ids[index] in selected_set
                    )
                    for rank, index in enumerate(ranked_indices, start=1):
                        selections.append(
                            {
                                **metadata,
                                "replicate_seed": seed,
                                "policy": policy,
                                "requested_k": budget,
                                "effective_k": score["effective_k"],
                                "is_exhaustive": score["is_exhaustive"],
                                "rank": rank,
                                "sequence_id": sequence_ids[index],
                                "probability": float(scores[index]),
                            }
                        )
            for policy in POLICIES:
                pairwise, summary = candidate_stability(policy_selections[policy])
                prefix = {
                    **metadata,
                    "policy": policy,
                    "requested_k": budget,
                    "effective_k": min(budget, len(labels)),
                    "n_lt_k": len(labels) < budget,
                    "is_exhaustive": min(budget, len(labels)) == len(labels),
                }
                jaccard_rows.append(pairwise.assign(**prefix))
                jaccard_summaries.append({**prefix, **summary})

        for policy in POLICIES:
            probabilities = {
                seed: score_arrays[(seed, policy)] for seed in repeated.SEEDS
            }
            pairwise, summary = rank_stability(probabilities)
            prefix = {**metadata, "policy": policy}
            rank_rows.append(pairwise.assign(**prefix))
            rank_summaries.append({**prefix, **summary})

    return {
        "per_construction": pd.DataFrame(per_construction),
        "screening_summary": pd.DataFrame(summaries),
        "candidate_selections": pd.DataFrame(selections),
        "candidate_pairwise_jaccard": pd.concat(jaccard_rows, ignore_index=True),
        "candidate_stability_summary": pd.DataFrame(jaccard_summaries),
        "rank_pairwise_spearman": pd.concat(rank_rows, ignore_index=True),
        "rank_stability_summary": pd.DataFrame(rank_summaries),
    }


def latex_escape(value: object) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_\allowbreak{}",
        "/": r"/\allowbreak{}",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(character, character) for character in str(value))


def endpoint_label(row) -> str:
    species = "E. coli" if row.species == "Escherichia coli" else "S. aureus"
    strain = str(row.strain).replace(str(row.species), "").strip()
    return f"{row.study_id} / {row.assay_id} / {species} {strain}"


def format_number(value: Any, signed: bool = False) -> str:
    return "NA" if pd.isna(value) else format(float(value), "+.3f" if signed else ".3f")


def generate_tables(generated: Path, tables: dict[str, pd.DataFrame]) -> None:
    summary = tables["screening_summary"]
    evaluable = summary.loc[
        summary.inference_undefined_reason.isna() & ~summary.is_exhaustive
    ].copy()
    lines = [
        r"\begingroup\scriptsize\setlength{\tabcolsep}{3pt}",
        r"\begin{longtable}{@{}>{\raggedright\arraybackslash}p{0.23\textwidth}rrrrrrrr@{}}",
        r"\caption{Fixed-budget screening utility on the frozen source-resolved $\mathrm{MIC}\leq32\,\mu$M, 70\%-neighbor-excluded cohorts. $\Delta$P@$k$ is fully matched minus unmatched, averaged across ten fixed fitted pairs. Intervals resample external 70\% sequence components, retain resamples containing one observed class because P@$k$ remains defined, and condition on the fitted models and selected source study. Rows where $k_{eff}=n$ are flagged in the machine-readable results and omitted here because the budget exhausts the cohort.}\label{tab:screening-utility}\\",
        r"\toprule Endpoint & $n$ & $n_+/n_-$ & $k$ & $k_{eff}$ & Prev. & Ceiling & \shortstack{Mean\\$\Delta$P@$k$} & \shortstack{95\%\\interval}\\",
        r"\midrule\endfirsthead",
        r"\toprule Endpoint & $n$ & $n_+/n_-$ & $k$ & $k_{eff}$ & Prev. & Ceiling & \shortstack{Mean\\$\Delta$P@$k$} & \shortstack{95\%\\interval}\\",
        r"\midrule\endhead",
    ]
    for row in evaluable.itertuples():
        interval = (
            f"[{format_number(row.lower95, True)}, {format_number(row.upper95, True)}]"
            if pd.notna(row.lower95)
            else latex_escape(str(row.interval_reason).replace("_", " "))
        )
        lines.append(
            f"{latex_escape(endpoint_label(row))} & {row.n} & {row.n_positive}/{row.n_negative} & "
            f"{row.requested_k} & {row.effective_k} & "
            f"{format_number(row.prevalence)} & {format_number(row.ceiling_precision)} & "
            f"{format_number(row.mean, True)} & {interval} " + r"\\"
        )
    lines += [r"\bottomrule", r"\end{longtable}", r"\endgroup"]
    (generated / "screening_utility.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    candidate = tables["candidate_stability_summary"]
    rank = tables["rank_stability_summary"]
    candidate = candidate.loc[
        candidate.n_two_class_endpoints.gt(0) & ~candidate.is_exhaustive
    ].merge(
        rank[STABILITY_KEYS + ["policy", "mean_spearman"]],
        on=STABILITY_KEYS + ["policy"],
        validate="many_to_one",
    )
    candidate = candidate.groupby(
        ["study_id", "assay_id", "policy", "requested_k"],
        as_index=False,
        sort=True,
    ).agg(
        n_cohorts=("cohort_signature", "nunique"),
        n_min=("n", "min"),
        n_max=("n", "max"),
        effective_k_min=("effective_k", "min"),
        effective_k_max=("effective_k", "max"),
        mean_jaccard=("mean_jaccard", "mean"),
        minimum_jaccard=("minimum_jaccard", "min"),
        mean_spearman=("mean_spearman", "mean"),
    )
    lines = [
        r"\begingroup\scriptsize\setlength{\tabcolsep}{3pt}",
        r"\begin{longtable}{@{}>{\raggedright\arraybackslash}p{0.23\textwidth}lrrrrrrr@{}}",
        r"\caption{Candidate and rank stability across the ten background constructions, summarized over distinct sequence-ID cohorts with at least one two-class endpoint. Repeated strain endpoints sharing an identical candidate cohort are represented once. Jaccard values compare deterministic top-$k$ sequence-ID sets over all 45 construction pairs; Spearman correlations use tie-aware ranks over the complete cohort. Rows where $k_{eff}=n$ are omitted because every candidate is selected. These are descriptive stability summaries, not uncertainty intervals.}\label{tab:screening-stability}\\",
        r"\toprule Source assay & Policy & $k$ & Cohorts & \shortstack{$n$\\range} & \shortstack{$k_{eff}$\\range} & \shortstack{Mean\\Jaccard} & \shortstack{Min.\\Jaccard} & \shortstack{Mean\\Spearman}\\",
        r"\midrule\endfirsthead",
        r"\toprule Source assay & Policy & $k$ & Cohorts & \shortstack{$n$\\range} & \shortstack{$k_{eff}$\\range} & \shortstack{Mean\\Jaccard} & \shortstack{Min.\\Jaccard} & \shortstack{Mean\\Spearman}\\",
        r"\midrule\endhead",
    ]
    for row in candidate.itertuples():
        policy = "Unmatched" if row.policy == "original_unmatched" else "Fully matched"
        effective = (
            str(row.effective_k_min)
            if row.effective_k_min == row.effective_k_max
            else f"{row.effective_k_min}--{row.effective_k_max}"
        )
        cohort_n = (
            str(row.n_min) if row.n_min == row.n_max else f"{row.n_min}--{row.n_max}"
        )
        source = f"{row.study_id} / {row.assay_id}"
        lines.append(
            f"{latex_escape(source)} & {policy} & {row.requested_k} & {row.n_cohorts} & "
            f"{cohort_n} & {effective} & "
            f"{format_number(row.mean_jaccard)} & {format_number(row.minimum_jaccard)} & "
            f"{format_number(row.mean_spearman)} " + r"\\"
        )
    lines += [r"\bottomrule", r"\end{longtable}", r"\endgroup"]
    (generated / "candidate_stability.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def source_hashes(root: Path) -> dict[str, str]:
    source = root / SOURCE
    repeated.verify(root, source)
    paths = [
        root / "code/bib_screening_utility.py",
        root / REQUIREMENTS,
        source / "provenance.json",
        *(source / f"{stage}.json" for stage in repeated.STAGES),
        source / "analysis/endpoint_membership.csv",
        source / "predictions/probabilities.csv",
    ]
    return {path.relative_to(root).as_posix(): digest(path) for path in paths}


def _inventory(directory: Path) -> dict[str, str]:
    return {
        path.relative_to(directory).as_posix(): digest(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _manifest_record(
    root: Path,
    output: Path,
    generated: Path,
    captured_source_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    result_hashes = _inventory(output)
    result_hashes.pop("manifest.json", None)
    generated_hashes = _inventory(generated)
    if set(result_hashes) != RESULT_FILENAMES:
        raise ValueError(
            "Screening result inventory contains unexpected or missing files"
        )
    if set(generated_hashes) != GENERATED_FILENAMES:
        raise ValueError(
            "Generated screening inventory contains unexpected or missing files"
        )
    return {
        "version": 2,
        "runtime_versions": pinned_runtime_versions(root),
        "source_sha256": captured_source_hashes or source_hashes(root),
        "result_sha256": result_hashes,
        "generated_sha256": generated_hashes,
        "publication_readiness_claimed": False,
    }


def _verification_record(memberships: pd.DataFrame) -> dict[str, Any]:
    selected = primary_memberships(memberships)
    endpoint_sizes: list[tuple[int, int]] = []
    nonempty_cohorts: set[tuple[str, str, str]] = set()
    for values, endpoint in selected.groupby(ENDPOINT_KEYS, sort=True, dropna=False):
        included = endpoint.loc[endpoint.included]
        positive = int(included.label.sum())
        negative = int(len(included) - positive)
        endpoint_sizes.append((positive, negative))
        if len(included):
            descriptor = dict(zip(ENDPOINT_KEYS, values))
            signature = cohort_signature(included.sequence_id.to_numpy(dtype=str))
            nonempty_cohorts.add(
                (str(descriptor["study_id"]), str(descriptor["assay_id"]), signature)
            )
    return {
        "status": "complete",
        "primary_definition": {
            "threshold_uM": THRESHOLD,
            "filter": FILTER,
            "species": list(PRIMARY_SPECIES),
            "model": MODEL,
            "policies": list(POLICIES),
            "replicate_seeds": list(repeated.SEEDS),
            "budgets": list(BUDGETS),
        },
        "n_endpoints": len(endpoint_sizes),
        "n_empty_endpoints": sum(
            positive + negative == 0 for positive, negative in endpoint_sizes
        ),
        "n_single_class_nonempty_endpoints": sum(
            positive + negative > 0 and (positive == 0 or negative == 0)
            for positive, negative in endpoint_sizes
        ),
        "n_two_class_endpoints": sum(
            positive > 0 and negative > 0 for positive, negative in endpoint_sizes
        ),
        "n_unique_nonempty_stability_cohorts": len(nonempty_cohorts),
        "n_exhaustive_endpoint_budgets": sum(
            positive + negative > 0
            and min(budget, positive + negative) == positive + negative
            for positive, negative in endpoint_sizes
            for budget in BUDGETS
        ),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_includes_one_class_resamples": True,
        "stability_deduplication": (
            "one_record_per_study_assay_and_sha256_of_sorted_sequence_ids"
        ),
        "exhaustive_budget_policy": (
            "retained_and_flagged_in_csv_but_omitted_from_generated_tables"
        ),
        "fitting_performed": False,
        "prospective_validation": False,
        "independent_laboratory_replication": False,
        "limitations": [
            "Retrospective selected published peptide cohorts",
            "Intervals condition on ten frozen fitted constructions and the selected source study",
            "Precision ceilings are determined by endpoint prevalence and effective budget",
            "Deterministic sequence-ID tie breaking can influence a top-k set at a score boundary",
            "One-class cohorts have descriptive yield but undefined comparative inference",
            "Full-cohort budgets do not measure prioritization and are omitted from generated tables",
        ],
    }


def build(root: Path) -> dict:
    output, generated = root / OUTPUT, root / GENERATED
    if (output.exists() and any(output.iterdir())) or (
        generated.exists() and any(generated.iterdir())
    ):
        raise ValueError(
            "Screening utility output already exists; preserve it before regeneration"
        )
    captured = source_hashes(root)
    source = root / SOURCE
    memberships = pd.read_csv(source / "analysis/endpoint_membership.csv")
    predictions = pd.read_csv(source / "predictions/probabilities.csv")
    tables = analyze(memberships, predictions)
    output.mkdir(parents=True, exist_ok=True)
    generated.mkdir(parents=True, exist_ok=True)
    if tuple(tables) != TABLE_NAMES:
        raise ValueError("Screening analysis returned an unexpected table inventory")
    for name, frame in tables.items():
        write_csv(output / f"{name}.csv", frame)
    generate_tables(generated, tables)

    write_json(output / "verification.json", _verification_record(memberships))
    assay.verify_hashes(root, captured)
    repeated.verify(root, source)
    manifest = _manifest_record(root, output, generated, captured)
    write_json(output / "manifest.json", manifest)
    return verify(root)


def verify(root: Path) -> dict:
    output, generated = root / OUTPUT, root / GENERATED
    manifest = assay.read_json(output / "manifest.json")
    if manifest != _manifest_record(root, output, generated):
        raise ValueError("Screening manifest does not match the canonical inventory")
    assay.verify_hashes(root, manifest["source_sha256"])
    repeated.verify(root, root / SOURCE)
    assay.verify_hashes(output, manifest["result_sha256"])
    assay.verify_hashes(generated, manifest["generated_sha256"])
    if set(_inventory(output)) != RESULT_FILENAMES | {"manifest.json"}:
        raise ValueError(
            "Screening result inventory contains unexpected or missing files"
        )
    if set(_inventory(generated)) != GENERATED_FILENAMES:
        raise ValueError(
            "Generated screening inventory contains unexpected or missing files"
        )

    source = root / SOURCE
    memberships = pd.read_csv(source / "analysis/endpoint_membership.csv")
    predictions = pd.read_csv(source / "predictions/probabilities.csv")
    expected_tables = analyze(memberships, predictions)
    for name in TABLE_NAMES:
        observed = pd.read_csv(output / f"{name}.csv")
        expected = pd.read_csv(StringIO(expected_tables[name].to_csv(index=False)))
        try:
            pd.testing.assert_frame_equal(
                observed,
                expected,
                check_dtype=False,
                check_exact=False,
                rtol=1e-12,
                atol=1e-12,
            )
        except AssertionError as error:
            raise ValueError(
                f"Screening table does not match sealed-input reconstruction: {name}"
            ) from error

    selected = primary_memberships(memberships)
    expected_endpoints = set(
        selected[ENDPOINT_KEYS].drop_duplicates().itertuples(index=False, name=None)
    )
    observed_summary = pd.read_csv(output / "screening_summary.csv")
    observed_endpoints = set(
        observed_summary[ENDPOINT_KEYS]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )
    if observed_endpoints != expected_endpoints:
        raise ValueError("Screening endpoints differ from sealed membership inventory")

    expected_verification = _verification_record(memberships)
    if assay.read_json(output / "verification.json") != expected_verification:
        raise ValueError("Screening verification summary does not match sealed inputs")

    with tempfile.TemporaryDirectory() as temporary:
        regenerated = Path(temporary)
        generate_tables(regenerated, expected_tables)
        if _inventory(regenerated) != manifest["generated_sha256"]:
            raise ValueError("Generated screening tables do not match reconstruction")

    drift = runtime_version_drift(manifest["runtime_versions"], runtime_versions())
    return {
        "status": "verified",
        "n_endpoints": expected_verification["n_endpoints"],
        "n_unique_nonempty_stability_cohorts": expected_verification[
            "n_unique_nonempty_stability_cohorts"
        ],
        "result_files": len(manifest["result_sha256"]),
        "generated_files": len(manifest["generated_sha256"]),
        "runtime_environment_matches_manifest": not drift,
        "runtime_version_drift": drift,
        "publication_readiness_claimed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    function = build if args.command == "build" else verify
    print(json.dumps(function(args.root.resolve()), indent=2))


if __name__ == "__main__":
    main()
