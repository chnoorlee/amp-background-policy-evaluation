"""Frozen, post-hoc background constructions and common-group model refits."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import time
import warnings
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV
from threadpoolctl import threadpool_limits

import bib_alignments
import bib_benchmark as primary
from feature_extraction import extract_feature_matrix
from reproducibility_data import MATCH_WINDOWS, _candidate_mask, load_amp_nonamp_frames


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results/bib_revision/background_robustness_20260914"
POLICY_MODES = {
    "original_unmatched": "original",
    "length_only_matched": "length",
    "covariate_only_matched": "covariate",
    "fully_matched": "full",
}
MODELS = ("covariates_LR", "descriptors35_LR")
SEEDS = tuple(range(1042, 1052))
PROTOCOL = {
    "version": 1,
    "status": "local_post_hoc_extension_not_public_preregistration",
    "positive_count": 1769,
    "candidate_count": 35861,
    "replicate_seeds": list(SEEDS),
    "policies": list(POLICY_MODES),
    "policy_seed": "SeedSequence([replicate_seed, zero_based_policy_index]).generate_state(1)[0]",
    "matching": "Independent row/column permutations and maximum-cardinality feasible matching; not uniform over assignments",
    "matching_windows": MATCH_WINDOWS,
    "original_unmatched": "Uniform candidate permutation, first 1769, without replacement",
    "positive_order": "Archived fully_matched_pairs.csv sorted by pair_id",
    "models": list(MODELS),
    "inner_folds": 3,
    "inner_seed": 42,
    "training_seed": 42,
    "threads": 4,
    "selection_metric": "average_precision",
    "C": [0.01, 0.1, 1.0],
    "group_identity": 0.7,
    "group_bidirectional_coverage": 0.8,
    "partition": "One sequence-component split of the complete selected union, projected to all 40 cohorts",
    "infeasible_policy": "Stop before any fit if a complete matching or any projected fold is infeasible; no seed search",
    "evaluation": "Training-only model selection and final refits; no external scoring in this module",
    "esm": "Resource inventory only; no embedding computation or ESM fits",
}


def policy_seed(seed: int, policy: str) -> int:
    return int(np.random.SeedSequence([seed, list(POLICY_MODES).index(policy)]).generate_state(1)[0])


def immutable_bytes(path: Path, content: bytes) -> None:
    if path.exists():
        if primary.digest(path) != hashlib.sha256(content).hexdigest():
            raise ValueError(f"Existing artifact differs; refusing overwrite: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def immutable_json(path: Path, value: object) -> None:
    immutable_bytes(path, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))


def immutable_csv(path: Path, frame: pd.DataFrame) -> None:
    immutable_bytes(path, frame.to_csv(index=False, lineterminator="\n").encode("utf-8"))


def output_hashes(output: Path, paths: list[Path]) -> dict:
    return {path.relative_to(output).as_posix(): primary.digest(path) for path in sorted(paths)}


def verify_hashes(base: Path, hashes: object) -> None:
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("Missing artifact hashes")
    for relative, expected in hashes.items():
        path = base / relative
        if not path.resolve().is_relative_to(base.resolve()) or not path.is_file() or primary.digest(path) != expected:
            raise ValueError(f"Artifact hash mismatch: {path}")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def source_paths(root: Path) -> list[Path]:
    names = [
        "data/apd3_natural_amps.fasta", "data/uniprot_non_amps_curated.fasta",
        "data/uniprot_reviewed_short_raw.fasta", "data/uniprot_non_amps_curated_metadata.json",
        "results/reproducibility/fully_matched_pairs.csv",
        "results/bib_revision/prepared/manifest.json",
        "results/strong_baselines/embedding_cache/facebook__esm2_t33_650M_UR50D_embeddings.npz",
        "docs/bib_revision/research_extension_protocol_20260914.md",
        "docs/bib_revision/background_robustness_protocol_20260914.md",
    ]
    names += [f"results/reproducibility/{policy}_benchmark.csv" for policy in POLICY_MODES]
    names += [f"code/{name}.py" for name in (
        "bib_background_robustness", "bib_benchmark", "bib_alignments", "feature_extraction",
        "reproducibility_data", "real_data_pipeline",
    )]
    return [root / name for name in names]


def context(root: Path) -> dict:
    paths = source_paths(root)
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise ValueError(f"Missing original source inputs: {missing}")
    metadata = read_json(root / "data/uniprot_non_amps_curated_metadata.json")
    for filename, key in (
        ("apd3_natural_amps.fasta", "apd3_fasta_sha256"),
        ("uniprot_non_amps_curated.fasta", "output_fasta_sha256"),
        ("uniprot_reviewed_short_raw.fasta", "source_fasta_sha256"),
    ):
        if primary.digest(root / "data" / filename) != metadata.get(key):
            raise ValueError(f"Original source metadata hash mismatch: {filename}")
    archived = read_json(root / "results/bib_revision/prepared/manifest.json")
    verify_hashes(root, {name.replace("\\", "/"): digest for name, digest in archived["input_sha256"].items()})
    return {
        "protocol": PROTOCOL,
        "input_sha256": output_hashes(root, paths),
        "runtime": {**primary.versions(), "joblib": importlib.metadata.version("joblib")},
        "job_inventory": [
            {"replicate_seed": seed, "policy": policy, "policy_seed": policy_seed(seed, policy), "model": model}
            for seed in SEEDS for policy in POLICY_MODES for model in MODELS
        ],
    }


def verified_protocol(root: Path, output: Path) -> dict:
    frozen = read_json(output / "protocol.json")
    if frozen != context(root):
        raise ValueError("Frozen protocol, runtime or original source hashes changed")
    return frozen


def verified_prepared(root: Path, output: Path) -> dict:
    verified_protocol(root, output)
    prepared = read_json(output / "prepared.json")
    if prepared.get("status") != "prepared" or prepared.get("protocol_sha256") != primary.digest(output / "protocol.json"):
        raise ValueError("Prepared protocol binding is invalid")
    required = {"prepared/fixed_positives.csv", "prepared/candidate_pool.csv", "prepared/universe.csv",
                "prepared/universe.fasta", "prepared/features.npz", "inventory/draws.csv", "inventory/eligibility.csv",
                "inventory/pairwise_overlap.csv", "inventory/overlap_summary.csv", "inventory/esm_resource_inventory.json"}
    required.update(f"prepared/{kind}/{seed}/{policy}.csv" for kind in ["pairs", "cohorts"] for seed in SEEDS for policy in POLICY_MODES)
    if set(prepared.get("output_sha256", {})) != required:
        raise ValueError("Prepared artifact inventory changed")
    if prepared.get("n_positive") != PROTOCOL["positive_count"] or prepared.get("n_candidate_pool") != PROTOCOL["candidate_count"] or prepared.get("n_cohorts") != len(SEEDS) * len(POLICY_MODES):
        raise ValueError("Prepared cohort inventory changed")
    verify_hashes(output, prepared.get("output_sha256"))
    return prepared


def fixed_positives(root: Path, amp: pd.DataFrame) -> pd.DataFrame:
    pairs = pd.read_csv(root / "results/reproducibility/fully_matched_pairs.csv").sort_values("pair_id")
    if len(pairs) != PROTOCOL["positive_count"] or pairs[["pair_id", "amp_index", "amp_sequence"]].isna().any().any():
        raise ValueError("Archived fixed-positive inventory is incomplete")
    if any(pairs[column].duplicated().any() for column in ["pair_id", "amp_index", "amp_sequence"]):
        raise ValueError("Archived fixed-positive identities are not unique")
    if not set(pairs.amp_sequence).issubset(set(amp.sequence)):
        raise ValueError("Archived positive is absent from the original APD3 pool")
    result = amp.set_index("sequence").loc[pairs.amp_sequence].reset_index()
    result["amp_index"] = pairs.amp_index.to_numpy(dtype=int)
    result["pair_id"] = np.arange(len(result), dtype=int)
    for key in ["length", "net_charge", "mean_hydrophobicity"]:
        if not np.allclose(result[key], pairs[f"amp_{key}"], rtol=1e-10, atol=1e-10):
            raise ValueError(f"Archived positive covariates do not reproduce: {key}")
    return result


def validate_pools(positive: pd.DataFrame, candidates: pd.DataFrame) -> None:
    required = ["sequence", "length", "net_charge", "mean_hydrophobicity"]
    for name, frame in [("positive", positive), ("candidate", candidates)]:
        if not set(required).issubset(frame) or frame[required].isna().any().any():
            raise ValueError(f"Missing {name} sequence or covariates")
        if frame.sequence.duplicated().any() or not np.isfinite(frame[required[1:]].to_numpy(dtype=float)).all():
            raise ValueError(f"Duplicate {name} sequence or nonfinite covariates")
    if set(positive.sequence).intersection(candidates.sequence):
        raise ValueError("Candidate pool overlaps fixed positives")


def matching_graph(positive: pd.DataFrame, candidates: pd.DataFrame, mode: str) -> csr_matrix:
    if mode not in {"full", "length", "covariate"}:
        raise ValueError(f"Unknown matching mode: {mode}")
    validate_pools(positive, candidates)
    lengths = candidates.length.to_numpy(dtype=float)
    charges = candidates.net_charge.to_numpy(dtype=float)
    hydrophobicities = candidates.mean_hydrophobicity.to_numpy(dtype=float)
    indices, pointers = [], [0]
    for _, row in positive.iterrows():
        eligible = np.flatnonzero(_candidate_mask(row, lengths, charges, hydrophobicities, mode))
        indices.append(eligible)
        pointers.append(pointers[-1] + len(eligible))
    joined = np.concatenate(indices) if indices else np.empty(0, dtype=int)
    return csr_matrix((np.ones(len(joined), dtype=np.int8), joined, np.array(pointers)),
                      shape=(len(positive), len(candidates)))


def randomized_matching(graph: csr_matrix, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rows, columns = rng.permutation(graph.shape[0]), rng.permutation(graph.shape[1])
    permuted = graph[rows][:, columns].tocsr()
    # CSR traversal must use the new column order, not the old adjacency order.
    permuted.sort_indices()
    matched = maximum_bipartite_matching(permuted, perm_type="column")
    if np.any(matched < 0):
        raise ValueError(f"Infeasible matching: {int((matched < 0).sum())} fixed positives unmatched")
    selected = np.empty(graph.shape[0], dtype=int)
    selected[rows] = columns[matched]
    if len(np.unique(selected)) != graph.shape[0] or np.any(np.asarray(graph[np.arange(len(selected)), selected]).ravel() == 0):
        raise AssertionError("Matching failed one-to-one eligibility validation")
    return selected


def select_background(positive: pd.DataFrame, candidates: pd.DataFrame, policy: str,
                      seed: int, graph: csr_matrix | None = None) -> np.ndarray:
    validate_pools(positive, candidates)
    mode = POLICY_MODES[policy]
    if mode == "original":
        if len(candidates) < len(positive):
            raise ValueError("Candidate pool is smaller than fixed-positive inventory")
        selected = np.random.default_rng(seed).permutation(len(candidates))[:len(positive)]
    else:
        graph = matching_graph(positive, candidates, mode) if graph is None else graph
        if graph.shape != (len(positive), len(candidates)):
            raise ValueError("Eligibility graph has a different pool shape")
        selected = randomized_matching(graph, seed)
    chosen = candidates.iloc[selected].reset_index(drop=True)
    if chosen.sequence.duplicated().any():
        raise AssertionError("Repeated background sequence within one construction")
    for key, window in MATCH_WINDOWS.items():
        if mode == "full" or (mode == "length" and key == "length") or (mode == "covariate" and key != "length"):
            if np.any(np.abs(positive[key].to_numpy() - chosen[key].to_numpy()) > window):
                raise AssertionError(f"Selected backgrounds violate {key} caliper")
    return selected


def pair_frame(positive: pd.DataFrame, candidates: pd.DataFrame, selected: np.ndarray,
               policy: str, seed: int) -> pd.DataFrame:
    background = candidates.iloc[selected].reset_index(drop=True)
    table = positive[["pair_id", "amp_index"]].copy()
    table["candidate_index"] = selected
    for field in ["header", "sequence", "length", "net_charge", "mean_hydrophobicity"]:
        table[f"amp_{field}"] = positive[field].to_numpy()
        table[f"nonamp_{field}"] = background[field].to_numpy()
    for field in MATCH_WINDOWS:
        table[f"{field}_abs_diff"] = np.abs(positive[field].to_numpy() - background[field].to_numpy())
    table["replicate_seed"] = seed
    table["policy_seed"] = policy_seed(seed, policy)
    table["policy"] = policy
    table["match_mode"] = POLICY_MODES[policy]
    return table


def cohort_frame(positive: pd.DataFrame, candidates: pd.DataFrame, selected: np.ndarray) -> pd.DataFrame:
    columns = ["sequence", "label", "source", "length", "net_charge", "mean_hydrophobicity"]
    pos = positive[columns].copy()
    neg = candidates.iloc[selected][columns].reset_index(drop=True)
    pos["pair_id"] = neg["pair_id"] = np.arange(len(positive))
    return primary.validate_frame(pd.concat([pos, neg], ignore_index=True), "repeated background", 2 * len(positive))


def esm_inventory(root: Path, sequences: list[str]) -> dict:
    cache_path = root / "results/strong_baselines/embedding_cache/facebook__esm2_t33_650M_UR50D_embeddings.npz"
    with np.load(cache_path, allow_pickle=True) as cache:
        cached = cache["sequences"].tolist()
    if len(set(cached)) != len(cached):
        raise ValueError("Inherited ESM cache has duplicate sequence indices")
    missing = sorted(set(sequences) - set(cached))
    return {
        "status": "inventory_only_no_embeddings_computed",
        "n_selected_union": len(sequences), "n_inherited": len(sequences) - len(missing),
        "n_missing": len(missing), "missing_residues": sum(map(len, missing)),
        "missing_length_min": min(map(len, missing), default=0),
        "missing_length_max": max(map(len, missing), default=0),
        "missing_vector_float32_bytes": len(missing) * 1280 * 4,
        "complete_vector_float32_bytes": len(sequences) * 1280 * 4,
        "missing_sequence_sha256": hashlib.sha256("\n".join(missing).encode("ascii")).hexdigest(),
        "cache_sha256": primary.digest(cache_path),
        "runtime_estimate": None,
        "runtime_estimate_reason": "No measured throughput on the current inference device; no timing claim inferred from counts",
        "provenance_limit": "Historical cache model revision is not recorded; fresh vectors require the existing compatibility check and recorded resolved revision",
    }


def prepare(root: Path, output: Path) -> dict:
    frozen = context(root)
    immutable_json(output / "protocol.json", frozen)
    if (output / "prepared.json").exists():
        return verified_prepared(root, output)
    generated = []

    def save_csv(relative: str, frame: pd.DataFrame) -> None:
        path = output / relative
        immutable_csv(path, frame)
        generated.append(path)

    amp, candidates = load_amp_nonamp_frames(root / "data")
    if len(amp) != 3127 or len(candidates) != PROTOCOL["candidate_count"]:
        raise ValueError("Original APD3 or curated-background pool count changed")
    positive = fixed_positives(root, amp)
    validate_pools(positive, candidates)
    save_csv("prepared/fixed_positives.csv", positive)
    save_csv("prepared/candidate_pool.csv", candidates)
    graphs, graph_inventory = {}, []
    for policy, mode in POLICY_MODES.items():
        if mode == "original":
            continue
        graph = matching_graph(positive, candidates, mode)
        graphs[policy] = graph
        degrees = np.diff(graph.indptr)
        graph_inventory.append({
            "policy": policy, "edge_count": int(graph.nnz), "eligible_candidate_union": len(np.unique(graph.indices)),
            "positive_degree_min": int(degrees.min()), "positive_degree_median": float(np.median(degrees)),
            "positive_degree_max": int(degrees.max()), "positive_degree_one": int((degrees == 1).sum()),
            "positive_degree_at_most_five": int((degrees <= 5).sum()),
        })
    frames, selections, draw_inventory = {}, {}, []
    for seed in SEEDS:
        for policy in POLICY_MODES:
            selected = select_background(positive, candidates, policy, policy_seed(seed, policy), graphs.get(policy))
            table = pair_frame(positive, candidates, selected, policy, seed)
            save_csv(f"prepared/pairs/{seed}/{policy}.csv", table)
            frame = cohort_frame(positive, candidates, selected)
            frames[(seed, policy)] = frame
            selections[(seed, policy)] = set(frame.loc[frame.label.eq(0), "sequence"])
            historical = pd.read_csv(root / f"results/reproducibility/{policy}_benchmark.csv")
            archived_set = set(historical.loc[historical.label.eq(0), "sequence"])
            draw_inventory.append({
                "replicate_seed": seed, "policy": policy, "policy_seed": policy_seed(seed, policy),
                "n_positive": len(positive), "n_background": len(selected),
                "n_overlap_original_background": len(selections[(seed, policy)] & archived_set),
                **{f"mean_{key}_abs_diff": float(table[f"{key}_abs_diff"].mean()) for key in MATCH_WINDOWS},
                **{f"max_{key}_abs_diff": float(table[f"{key}_abs_diff"].max()) for key in MATCH_WINDOWS},
            })
        print(f"Prepared background replicate {seed}", flush=True)
    primary.validate_policies({f"{seed}:{policy}": frame for (seed, policy), frame in frames.items()})
    sequences = sorted(set().union(*(set(frame.sequence) for frame in frames.values())))
    sequence_index = {sequence: index for index, sequence in enumerate(sequences)}
    positive_set = set(positive.sequence)
    universe = pd.DataFrame({
        "sequence_id": [f"b{index:05d}" for index in range(len(sequences))], "sequence": sequences,
        "label": [int(sequence in positive_set) for sequence in sequences],
    })
    save_csv("prepared/universe.csv", universe)
    fasta = output / "prepared/universe.fasta"
    immutable_bytes(fasta, "".join(f">{row.sequence_id}\n{row.sequence}\n" for row in universe.itertuples()).encode("ascii"))
    generated.append(fasta)
    for (seed, policy), frame in frames.items():
        frame["universe_index"] = frame.sequence.map(sequence_index)
        frame["sequence_id"] = frame.universe_index.map(lambda index: f"b{index:05d}")
        save_csv(f"prepared/cohorts/{seed}/{policy}.csv", frame)
    overlaps = []
    for policy in POLICY_MODES:
        for left, right in combinations(SEEDS, 2):
            a, b = selections[(left, policy)], selections[(right, policy)]
            overlaps.append({"policy": policy, "seed_left": left, "seed_right": right,
                             "intersection": len(a & b), "union": len(a | b),
                             "overlap_fraction": len(a & b) / len(positive), "jaccard": len(a & b) / len(a | b)})
    overlap_frame = pd.DataFrame(overlaps)
    overlap_summary = []
    for policy, group in overlap_frame.groupby("policy", sort=False):
        overlap_summary.append({"policy": policy, "unique_backgrounds_across_replicates": len(set().union(*(selections[(seed, policy)] for seed in SEEDS))),
                                "mean_overlap_fraction": float(group.overlap_fraction.mean()),
                                "min_overlap_fraction": float(group.overlap_fraction.min()),
                                "max_overlap_fraction": float(group.overlap_fraction.max()),
                                "mean_jaccard": float(group.jaccard.mean())})
    save_csv("inventory/draws.csv", pd.DataFrame(draw_inventory))
    save_csv("inventory/eligibility.csv", pd.DataFrame(graph_inventory))
    save_csv("inventory/pairwise_overlap.csv", overlap_frame)
    save_csv("inventory/overlap_summary.csv", pd.DataFrame(overlap_summary))
    print(f"Extracting fixed descriptors for selected union of {len(sequences)} sequences", flush=True)
    descriptors = extract_feature_matrix(sequences, "aac+pcp").astype(np.float32)
    features = {"descriptors35": descriptors, "covariates": descriptors[:, [29, 24, 20]]}
    if descriptors.shape != (len(sequences), 35) or not np.isfinite(descriptors).all():
        raise ValueError("Invalid descriptor matrix")
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **features)
    feature_path = output / "prepared/features.npz"
    immutable_bytes(feature_path, buffer.getvalue())
    generated.append(feature_path)
    estimate = esm_inventory(root, sequences)
    estimate_path = output / "inventory/esm_resource_inventory.json"
    immutable_json(estimate_path, estimate)
    generated.append(estimate_path)
    prepared = {
        "status": "prepared", "protocol_sha256": primary.digest(output / "protocol.json"),
        "n_positive": len(positive), "n_candidate_pool": len(candidates), "n_cohorts": len(frames),
        "n_selected_union": len(sequences), "n_selected_background_union": len(sequences) - len(positive),
        "feature_dimensions": {name: matrix.shape[1] for name, matrix in features.items()},
        "esm_inventory": estimate, "overlap_summary": overlap_summary,
        "output_sha256": output_hashes(output, generated),
    }
    immutable_json(output / "prepared.json", prepared)
    return verified_prepared(root, output)


def project_splits(frame: pd.DataFrame, common: pd.DataFrame) -> tuple[pd.DataFrame, list, list]:
    if common.sequence_id.duplicated().any() or frame.sequence_id.duplicated().any():
        raise ValueError("Duplicate sequence identity in split projection")
    projected = frame[["sequence_id", "label"]].merge(common[["sequence_id", "label", "group", "fold"]],
                                                      on="sequence_id", how="left", suffixes=("", "_common"), validate="one_to_one")
    if projected.isna().any().any() or not projected.label.eq(projected.label_common).all():
        raise ValueError("Common split projection lost sequences or changed labels")
    projected = projected.drop(columns="label_common")
    if not projected.fold.isin(range(PROTOCOL["inner_folds"])).all():
        raise ValueError("Projected inner fold is outside the frozen fold inventory")
    if projected.groupby("group").fold.nunique().gt(1).any():
        raise ValueError("Sequence component crosses projected fold boundaries")
    splits, audit = [], []
    for fold in range(PROTOCOL["inner_folds"]):
        train = np.flatnonzero(projected.fold.ne(fold).to_numpy())
        valid = np.flatnonzero(projected.fold.eq(fold).to_numpy())
        row = {"fold": fold, "n_train": len(train), "n_valid": len(valid),
               "train_positive": int(projected.iloc[train].label.sum()),
               "valid_positive": int(projected.iloc[valid].label.sum()),
               "feasible": projected.iloc[train].label.nunique() == 2 and projected.iloc[valid].label.nunique() == 2}
        audit.append(row)
        splits.append((train, valid))
    return projected, splits, audit


def align(root: Path, output: Path) -> dict:
    verified_prepared(root, output)
    if (output / "alignment_preflight.json").exists():
        return verified_alignment(root, output)
    fasta = output / "prepared/universe.fasta"
    destination = output / "alignments"
    manifest_path = destination / "manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest.get("status") != "complete":
            raise ValueError("Incomplete alignment output exists; do not silently reuse or overwrite it")
    else:
        manifest = bib_alignments.search(fasta, fasta, destination, threads=PROTOCOL["threads"])
    primary.validate_alignment_manifest(destination / "edges.tsv", fasta)
    if manifest.get("raw_sha256") != primary.digest(destination / "raw_alignments.tsv"):
        raise ValueError("Raw alignment hash mismatch")
    binary = bib_alignments.ROOT / ".tools/linux/mmseqs2/usr/bin/mmseqs-avx2"
    if manifest.get("binary_sha256") != primary.digest(binary):
        raise ValueError("Alignment binary changed")
    universe = pd.read_csv(output / "prepared/universe.csv")
    edges = primary.load_edges(destination / "edges.tsv", set(universe.sequence_id))
    groups, links = primary.sequence_groups(universe.sequence_id.tolist(), edges, PROTOCOL["group_identity"])
    common = universe[["sequence_id", "label"]].copy()
    common["group"], common["fold"] = groups, -1
    try:
        split = primary.checked_splits(universe.label.to_numpy(), groups, PROTOCOL["inner_folds"], PROTOCOL["inner_seed"], True)
        primary.validate_edge_boundaries(split, links, len(universe))
    except ValueError as error:
        immutable_json(output / "alignment_failure.json", {"status": "infeasible", "stage": "common_union_split", "reason": str(error),
                                                          "prepared_sha256": primary.digest(output / "prepared.json"),
                                                          "alignment_manifest_sha256": primary.digest(manifest_path)})
        raise
    for fold, (_, valid) in enumerate(split):
        common.loc[valid, "fold"] = fold
    common_path = output / "splits/common.csv"
    immutable_csv(common_path, common)
    generated = [manifest_path, destination / "raw_alignments.tsv", destination / "edges.tsv", common_path]
    audit: list[dict] = []
    for seed in SEEDS:
        for policy in POLICY_MODES:
            frame = pd.read_csv(output / f"prepared/cohorts/{seed}/{policy}.csv")
            projected, _, rows = project_splits(frame, common)
            path = output / f"splits/{seed}/{policy}.csv"
            immutable_csv(path, projected)
            generated.append(path)
            audit.extend({"replicate_seed": seed, "policy": policy, **row} for row in rows)
    audit_path = output / "splits/audit.csv"
    immutable_csv(audit_path, pd.DataFrame(audit))
    generated.append(audit_path)
    result = {"status": "ready" if all(row["feasible"] for row in audit) else "infeasible",
              "prepared_sha256": primary.digest(output / "prepared.json"),
              "n_groups": int(len(np.unique(groups))), "largest_group": int(np.bincount(groups).max()),
              "n_projected_cohorts": len(SEEDS) * len(POLICY_MODES),
              "failed_projected_folds": [row for row in audit if not row["feasible"]],
              "output_sha256": output_hashes(output, generated)}
    immutable_json(output / "alignment_preflight.json", result)
    return verified_alignment(root, output)


def verified_alignment(root: Path, output: Path) -> dict:
    verified_prepared(root, output)
    manifest = read_json(output / "alignment_preflight.json")
    if manifest.get("prepared_sha256") != primary.digest(output / "prepared.json"):
        raise ValueError("Alignment preflight input binding changed")
    required = {"alignments/manifest.json", "alignments/raw_alignments.tsv", "alignments/edges.tsv",
                "splits/common.csv", "splits/audit.csv"}
    required.update(f"splits/{seed}/{policy}.csv" for seed in SEEDS for policy in POLICY_MODES)
    if set(manifest.get("output_sha256", {})) != required or manifest.get("n_projected_cohorts") != len(SEEDS) * len(POLICY_MODES):
        raise ValueError("Alignment preflight artifact inventory changed")
    verify_hashes(output, manifest.get("output_sha256"))
    if manifest.get("status") != "ready" or manifest.get("failed_projected_folds"):
        raise ValueError("Frozen common or projected inner splits are infeasible; fitting is prohibited")
    return manifest


def cached_model(job_dir: Path, fingerprint: str, identity: dict) -> dict | None:
    result_path, model_path = job_dir / "result.json", job_dir / "model.joblib"
    receipt_path = job_dir / "receipt.json"
    if not result_path.exists():
        if model_path.exists() or receipt_path.exists():
            raise ValueError(f"Uncommitted fitted model exists: {job_dir}")
        return None
    if not receipt_path.is_file():
        raise ValueError(f"Uncommitted model result has no hash receipt: {job_dir}")
    receipt = read_json(receipt_path)
    if set(receipt) != {"result.json", "model.joblib"}:
        raise ValueError(f"Invalid model hash receipt: {job_dir}")
    verify_hashes(job_dir, receipt)
    record = read_json(result_path)
    if record.get("fingerprint") != fingerprint or any(record.get(key) != value for key, value in identity.items()):
        raise ValueError(f"Cached model identity mismatch: {job_dir}")
    if not model_path.is_file() or record.get("model_sha256") != primary.digest(model_path):
        raise ValueError(f"Cached model hash mismatch: {job_dir}")
    return record


def training_binding(output: Path) -> dict:
    inventory = read_json(output / "protocol.json")["job_inventory"]
    binding = {"protocol_sha256": primary.digest(output / "protocol.json"),
               "prepared_sha256": primary.digest(output / "prepared.json"),
               "alignment_preflight_sha256": primary.digest(output / "alignment_preflight.json"),
               "job_inventory": inventory}
    return {"fingerprint": primary.object_digest(binding), **binding}


def verified_training(root: Path, output: Path) -> dict:
    verified_alignment(root, output)
    expected = training_binding(output)
    if read_json(output / "training_manifest.json") != expected:
        raise ValueError("Training manifest input binding changed")
    completion = read_json(output / "training_completion.json")
    inventory = expected["job_inventory"]
    if completion.get("fingerprint") != expected["fingerprint"] or completion.get("status") != "complete" or completion.get("n_models") != len(inventory):
        raise ValueError("Training completion identity changed")
    required = {"training_manifest.json", "training_inventory.csv"}
    for identity in inventory:
        relative = f"models/{identity['replicate_seed']}/{identity['policy']}/{identity['model']}"
        required.update({f"{relative}/result.json", f"{relative}/model.joblib", f"{relative}/receipt.json"})
        expected_identity = {**identity,
                             "cohort_sha256": primary.digest(output / f"prepared/cohorts/{identity['replicate_seed']}/{identity['policy']}.csv"),
                             "split_sha256": primary.digest(output / f"splits/{identity['replicate_seed']}/{identity['policy']}.csv")}
        if cached_model(output / relative, expected["fingerprint"], expected_identity) is None:
            raise ValueError(f"Completed training inventory lacks fitted model: {relative}")
    if set(completion.get("output_sha256", {})) != required:
        raise ValueError("Training completion artifact inventory changed")
    verify_hashes(output, completion.get("output_sha256"))
    return completion


def train(root: Path, output: Path) -> dict:
    verified_alignment(root, output)
    binding = training_binding(output)
    inventory, fingerprint = binding["job_inventory"], binding["fingerprint"]
    immutable_json(output / "training_manifest.json", binding)
    if (output / "training_completion.json").exists():
        return verified_training(root, output)
    with np.load(output / "prepared/features.npz", allow_pickle=False) as archive:
        features = {name: archive[name] for name in archive.files}
    common = pd.read_csv(output / "splits/common.csv")
    results, generated = [], [output / "training_manifest.json"]
    for identity in inventory:
        seed, policy, model_name = identity["replicate_seed"], identity["policy"], identity["model"]
        job_dir = output / f"models/{seed}/{policy}/{model_name}"
        cohort_path = output / f"prepared/cohorts/{seed}/{policy}.csv"
        split_path = output / f"splits/{seed}/{policy}.csv"
        expected_identity = {**identity, "cohort_sha256": primary.digest(cohort_path), "split_sha256": primary.digest(split_path)}
        previous = cached_model(job_dir, fingerprint, expected_identity)
        if previous is None:
            frame = pd.read_csv(cohort_path)
            projected, splits, audit = project_splits(frame, common)
            if not all(row["feasible"] for row in audit):
                raise ValueError("Infeasible projected split reached fitting")
            pd.testing.assert_frame_equal(projected, pd.read_csv(split_path), check_dtype=False, check_exact=True)
            estimator, grid, feature_name = primary.make_model(model_name, PROTOCOL["training_seed"], PROTOCOL["threads"])
            x = features[feature_name][frame.universe_index.to_numpy(dtype=int)]
            search = GridSearchCV(estimator, grid, scoring="average_precision", cv=splits, refit=True,
                                  n_jobs=1, error_score="raise", return_train_score=False)
            started = time.perf_counter()
            with warnings.catch_warnings(), threadpool_limits(limits=PROTOCOL["threads"]):
                warnings.simplefilter("error", ConvergenceWarning)
                search.fit(x, frame.label.to_numpy(dtype=int))
            seconds = time.perf_counter() - started
            job_dir.mkdir(parents=True, exist_ok=True)
            temporary = job_dir / "model.joblib.tmp"
            joblib.dump(search.best_estimator_, temporary, compress=3)
            temporary.replace(job_dir / "model.joblib")
            previous = {"fingerprint": fingerprint, **identity, "feature_name": feature_name,
                        "n_train": len(frame), "n_features": x.shape[1], "selected_params": search.best_params_,
                        "inner_AP": float(search.best_score_), "candidate_params": search.cv_results_["params"],
                        "candidate_mean_AP": search.cv_results_["mean_test_score"].tolist(),
                        "candidate_std_AP": search.cv_results_["std_test_score"].tolist(),
                        "candidate_fold_AP": [search.cv_results_[f"split{fold}_test_score"].tolist() for fold in range(PROTOCOL["inner_folds"])],
                        "fit_seconds": seconds, "cohort_sha256": primary.digest(cohort_path),
                        "split_sha256": primary.digest(split_path), "model_sha256": primary.digest(job_dir / "model.joblib")}
            immutable_json(job_dir / "result.json", previous)
            immutable_json(job_dir / "receipt.json", output_hashes(job_dir, [job_dir / "result.json", job_dir / "model.joblib"]))
            print(f"Fitted {seed} {policy} {model_name}, inner AP={previous['inner_AP']:.6f}", flush=True)
        else:
            print(f"Verified resume {seed} {policy} {model_name}", flush=True)
        results.append(previous)
        generated.extend([job_dir / "result.json", job_dir / "model.joblib", job_dir / "receipt.json"])
    summary_path = output / "training_inventory.csv"
    immutable_csv(summary_path, pd.DataFrame([{key: row[key] for key in ["replicate_seed", "policy", "policy_seed", "model", "n_train", "n_features", "inner_AP", "fit_seconds", "model_sha256"]} for row in results]))
    generated.append(summary_path)
    completion = {"status": "complete", "fingerprint": fingerprint, "n_models": len(results),
                  "external_evaluation": "not_performed", "output_sha256": output_hashes(output, generated)}
    immutable_json(output / "training_completion.json", completion)
    return verified_training(root, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "align", "train", "verify"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.resolve() == (args.root / "results/bib_revision").resolve():
        parser.error("Use the separate background-robustness output directory")
    if args.command == "prepare":
        result = prepare(args.root, args.output)
    elif args.command == "align":
        result = align(args.root, args.output)
    elif args.command == "train":
        result = train(args.root, args.output)
    else:
        result = verified_prepared(args.root, args.output)
        if (args.output / "alignment_preflight.json").exists():
            result = verified_alignment(args.root, args.output)
        if (args.output / "training_completion.json").exists():
            result = verified_training(args.root, args.output)
    print(json.dumps({key: value for key, value in result.items() if key != "output_sha256"}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
