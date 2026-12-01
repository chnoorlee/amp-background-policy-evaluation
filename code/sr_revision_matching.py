"""Reviewer-requested maximum-cardinality sensitivity on the original AMP draw."""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import warnings
from itertools import combinations

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, save_npz
from scipy.sparse.csgraph import maximum_bipartite_matching
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV
from threadpoolctl import threadpool_limits

import bib_alignments
import bib_background_robustness as background
import bib_benchmark as primary
import bib_matchability_audit as audit
from feature_extraction import extract_feature_matrix
import reproducibility_data as reproducibility
import bib_assay_transfer as assay
import bib_background_assay_transfer as assay_background


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/bib_revision/scientific_reports_revision_20261114/matching"
SEEDS = (42, 43, 44)
SCHEMES = ("random", "sequence70", "sequence40")
MODELS = ("covariates_LR", "descriptors35_LR")
EXTERNAL_SEEDS = tuple(range(1042, 1052))
EXTERNAL_POLICIES = ("original_unmatched", "fully_matched")
PROTOCOL = {
    "analysis": "post-review sensitivity, not a public preregistration",
    "sample": "original seed-42 draw of 3000 from 3127 APD3 sequences",
    "candidate_pool": "original 35861 curated UniProt annotation-defined backgrounds",
    "calipers": reproducibility.MATCH_WINDOWS,
    "matching": "initialize archived greedy assignment, augment unmatched left vertices to maximum cardinality",
    "traversal": "seed42 positive and candidate permutations; no activity outcomes used",
    "cohort": "all original 1769 positives retained; additions fixed before model fitting",
    "other_policies": "random seed45; complete maximum-cardinality length and covariate assignments seeds43 and44",
    "nested_internal": {"models": list(MODELS), "schemes": list(SCHEMES),
                        "seeds": list(SEEDS), "outer_folds": 5, "inner_folds": 3,
                        "selection": "AP", "C": [0.01, 0.1, 1.0]},
    "interpretation": "joint cohort-and-allocation sensitivity, not a causal matching estimator or a general APD3 population analysis",
}


def seal_json(path: Path, value: dict) -> None:
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError(f"Existing sealed artifact differs: {path}")
        return
    primary.write_json(path, value)


def augment_matching(graph: csr_matrix, initial: np.ndarray, seed: int = 42) -> tuple[np.ndarray, int]:
    """Extend an existing valid matching without dropping an already matched positive."""
    selected = np.asarray(initial, dtype=np.int64).copy()
    if selected.shape != (graph.shape[0],):
        raise ValueError("Initial matching has the wrong shape")
    matched = np.flatnonzero(selected >= 0)
    if len(np.unique(selected[matched])) != len(matched):
        raise ValueError("Initial matching reuses candidates")
    if len(matched) and ((selected[matched] >= graph.shape[1]).any() or np.any(np.asarray(graph[matched, selected[matched]]).ravel() == 0)):
        raise ValueError("Initial matching contains an ineligible edge")
    owners = np.full(graph.shape[1], -1, dtype=np.int64)
    owners[selected[matched]] = matched
    rng = np.random.default_rng(seed)
    candidate_order = rng.permutation(graph.shape[1])
    rank = np.empty(graph.shape[1], dtype=np.int64)
    rank[candidate_order] = np.arange(graph.shape[1])
    adjacency = [graph.indices[graph.indptr[left]:graph.indptr[left + 1]] for left in range(graph.shape[0])]
    adjacency = [right[np.argsort(rank[right], kind="stable")] for right in adjacency]
    additions = 0
    for root in rng.permutation(graph.shape[0]):
        if selected[root] >= 0:
            continue
        parent = np.full(graph.shape[1], -1, dtype=np.int64)
        visited_left = np.zeros(graph.shape[0], dtype=bool)
        visited_left[root] = True
        queue = deque([int(root)])
        free = -1
        while queue and free < 0:
            left = queue.popleft()
            for right in adjacency[left]:
                if parent[right] >= 0:
                    continue
                parent[right] = left
                owner = owners[right]
                if owner < 0:
                    free = int(right)
                    break
                if not visited_left[owner]:
                    visited_left[owner] = True
                    queue.append(int(owner))
        if free < 0:
            continue
        while free >= 0:
            left = int(parent[free])
            previous = int(selected[left])
            selected[left] = free
            owners[free] = left
            free = previous
        additions += 1
    if (selected[matched] < 0).any():
        raise AssertionError("An original matched positive was dropped")
    return selected, additions


def vertex_cover_certificate(graph: csr_matrix, selected: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    owners = np.full(graph.shape[1], -1, dtype=np.int64)
    matched = selected >= 0
    owners[selected[matched]] = np.flatnonzero(matched)
    reached_left = ~matched
    reached_right = np.zeros(graph.shape[1], dtype=bool)
    queue = deque(np.flatnonzero(reached_left).tolist())
    while queue:
        left = queue.popleft()
        for right in graph.indices[graph.indptr[left]:graph.indptr[left + 1]]:
            if selected[left] == right or reached_right[right]:
                continue
            reached_right[right] = True
            owner = owners[right]
            if owner < 0:
                raise AssertionError("Final matching still has an augmenting path")
            if not reached_left[owner]:
                reached_left[owner] = True
                queue.append(int(owner))
    left_cover, right_cover = ~reached_left, reached_right
    rows, columns = graph.nonzero()
    if not np.all(left_cover[rows] | right_cover[columns]):
        raise AssertionError("The proposed vertex cover does not cover every edge")
    if left_cover.sum() + right_cover.sum() != matched.sum():
        raise AssertionError("Vertex cover and matching cardinalities differ")
    return left_cover, right_cover


def prepare(root: Path, output: Path) -> dict:
    audit.verify_expected_hashes(root, audit.EXPECTED_SOURCE_SHA256, "original source")
    audit.verify_expected_hashes(root, audit.EXPECTED_FROZEN_OUTPUT_SHA256, "archived matching")
    binding = {"protocol": PROTOCOL, "source_sha256": audit.EXPECTED_SOURCE_SHA256,
               "archived_sha256": audit.EXPECTED_FROZEN_OUTPUT_SHA256,
               "runner_sha256": primary.digest(Path(__file__)), "software": primary.versions()}
    seal_json(output / "protocol.json", binding)
    positives, candidates = reproducibility.load_amp_nonamp_frames(root / "data")
    order = np.random.default_rng(42).permutation(len(positives))[:3000]
    sampled = positives.iloc[order].reset_index(drop=True).copy()
    sampled["amp_index"] = np.arange(len(sampled))
    graph = background.matching_graph(sampled, candidates, "full")
    old = pd.read_csv(root / "results/reproducibility/fully_matched_pairs.csv")
    candidate_index = {sequence: index for index, sequence in enumerate(candidates.sequence)}
    initial = np.full(len(sampled), -1, dtype=np.int64)
    for row in old.itertuples():
        if sampled.iloc[row.amp_index].sequence != row.amp_sequence:
            raise ValueError("Original sampled positive order does not reproduce")
        initial[row.amp_index] = candidate_index[row.nonamp_sequence]
    selected, additions = augment_matching(graph, initial)
    optimum = int((maximum_bipartite_matching(graph, perm_type="column") >= 0).sum())
    if int((selected >= 0).sum()) != optimum:
        raise AssertionError("Augmenting-path matching is not maximum cardinality")
    if optimum != 1848 or additions != 79:
        raise AssertionError("Unexpected original-pool matching result; inspect source binding")
    left_cover, right_cover = vertex_cover_certificate(graph, selected)
    output.mkdir(parents=True, exist_ok=True)
    save_npz(output / "eligibility_graph.npz", graph)
    membership = sampled[["amp_index", "sequence", "length", "net_charge", "mean_hydrophobicity"]].copy()
    membership["apd3_pool_index"] = order
    membership["original_retained"] = initial >= 0
    membership["expanded_retained"] = selected >= 0
    membership["added"] = (initial < 0) & (selected >= 0)
    membership["candidate_degree"] = graph.getnnz(axis=1)
    membership["original_candidate_index"] = initial
    membership["expanded_candidate_index"] = selected
    membership["in_minimum_vertex_cover"] = left_cover
    membership["group"] = np.select([membership.original_retained, membership.added],
                                   ["original_retained", "added"], default="expanded_excluded")
    primary.write_csv(output / "membership.csv", membership)
    primary.write_csv(output / "candidate_vertex_cover.csv", pd.DataFrame({
        "candidate_index": np.arange(len(candidates)), "in_minimum_vertex_cover": right_cover}))
    summaries = []
    for group, part in membership.groupby("group", sort=True):
        for column in ("length", "net_charge", "mean_hydrophobicity", "candidate_degree"):
            values = part[column]
            summaries.append({"group": group, "variable": column, "n": len(part),
                              "mean": values.mean(), "sd": values.std(ddof=1),
                              "median": values.median(), "q1": values.quantile(.25),
                              "q3": values.quantile(.75), "zero_count": int(values.eq(0).sum())})
    primary.write_csv(output / "group_summary.csv", pd.DataFrame(summaries))
    positive = sampled.loc[selected >= 0].reset_index(drop=True).copy()
    positive["pair_id"] = np.arange(len(positive))
    assignments = {
        "fully_matched": selected[selected >= 0],
        "original_unmatched": np.random.default_rng(45).permutation(len(candidates))[:len(positive)],
        "length_only_matched": background.randomized_matching(background.matching_graph(positive, candidates, "length"), 43),
        "covariate_only_matched": background.randomized_matching(background.matching_graph(positive, candidates, "covariate"), 44),
    }
    frames = {}
    for policy in primary.POLICIES:
        chosen = assignments[policy]
        frame = background.cohort_frame(positive, candidates, chosen)
        frames[policy] = frame
        table = background.pair_frame(positive, candidates, chosen, policy, 42)
        primary.write_csv(output / "pairs" / f"{policy}.csv", table)
    primary.validate_policies(frames)
    sequences = sorted(set().union(*(set(frame.sequence) for frame in frames.values())))
    universe = pd.DataFrame({"sequence_id": [f"m{i:05d}" for i in range(len(sequences))], "sequence": sequences})
    destination = output / "prepared"
    primary.write_csv(destination / "universe.csv", universe)
    (destination / "universe.fasta").write_text("".join(f">{row.sequence_id}\n{row.sequence}\n" for row in universe.itertuples()), encoding="ascii")
    index = {sequence: i for i, sequence in enumerate(sequences)}
    for policy, frame in frames.items():
        frame["universe_index"] = frame.sequence.map(index)
        frame["sequence_id"] = frame.universe_index.map(lambda value: f"m{value:05d}")
        primary.write_csv(destination / f"{policy}.csv", frame)
    descriptors = extract_feature_matrix(sequences, "all").astype(np.float32)
    matrices = {"covariates": descriptors[:, [429, 424, 420]],
                "descriptors35": np.concatenate([descriptors[:, :20], descriptors[:, 420:435]], axis=1),
                "descriptors460": descriptors}
    if any(not np.isfinite(matrix).all() for matrix in matrices.values()):
        raise ValueError("Nonfinite features")
    np.savez_compressed(destination / "features.npz", **matrices)
    manifest = {"protocol": primary.PROTOCOL, "n_universe": len(sequences),
                "n_rows_per_policy": {policy: len(frame) for policy, frame in frames.items()},
                "feature_extractor_sha256": primary.digest(root / "code/feature_extraction.py"),
                "feature_dimensions": {name: matrix.shape[1] for name, matrix in matrices.items()},
                "software": primary.versions(), "revision_protocol_sha256": primary.digest(output / "protocol.json"),
                "prepared_sha256": {path.name: primary.digest(path) for path in destination.iterdir() if path.suffix in {".csv", ".fasta", ".npz"}}}
    primary.write_json(destination / "manifest.json", manifest)
    old_mask = initial >= 0
    verification = {"original_sampled": len(sampled), "candidate_pool": len(candidates),
                    "eligible_positives": int((graph.getnnz(axis=1) > 0).sum()),
                    "edges": int(graph.nnz), "maximum_cardinality": optimum,
                    "archived_retained": int(old_mask.sum()), "added": additions,
                    "old_positives_lost": int((old_mask & (selected < 0)).sum()),
                    "old_partners_unchanged": int((initial[old_mask] == selected[old_mask]).sum()),
                    "old_partners_changed": int((initial[old_mask] != selected[old_mask]).sum()),
                    "zero_degree": int((graph.getnnz(axis=1) == 0).sum()),
                    "eligible_but_not_simultaneously_allocated": int(((graph.getnnz(axis=1) > 0) & (selected < 0)).sum()),
                    "minimum_vertex_cover_size": int(left_cover.sum() + right_cover.sum()),
                    "maximum_verified_by_scipy": True, "minimum_vertex_cover_verified": True,
                    "all_original_positives_retained": True, "n_expanded_universe": len(sequences),
                    "fitting_performed": False}
    primary.write_json(output / "matching_verification.json", verification)
    print(json.dumps(verification, indent=2), flush=True)
    return verification


def align(output: Path, threads: int) -> dict:
    fasta = output / "prepared/universe.fasta"
    path = output / "alignments/edges.tsv"
    if path.exists():
        primary.validate_alignment_manifest(path, fasta)
        return json.loads(path.with_name("manifest.json").read_text(encoding="utf-8"))
    return bib_alignments.search(fasta, fasta, output / "alignments", threads=threads)


def internal(output: Path, threads: int, models: list[str]) -> str:
    args = argparse.Namespace(output=output, edges=None, schemes=list(SCHEMES),
                              policies=list(primary.POLICIES), seeds=list(SEEDS),
                              models=models, outer_folds=5, inner_folds=3, threads=threads,
                              smoke=False, command="run")
    return primary.run(args)


def external_prepare(root: Path, output: Path) -> dict:
    destination = output / "external"
    protocol = {"analysis": "post-review expanded-cohort transfer sensitivity",
                "matching_protocol_sha256": primary.digest(output / "protocol.json"),
                "membership_sha256": primary.digest(output / "membership.csv"),
                "construction_seeds": list(EXTERNAL_SEEDS), "policies": list(EXTERNAL_POLICIES),
                "construction": "existing randomized maximum-cardinality approach on fixed expanded1848 positives",
                "features": "exact pinned ESM revision08e4846e537177426273712802403f7ba8261b6c; residue mean excluding specials; float32; TF32 disabled",
                "selection": {"inner_scheme": "sequence70", "folds": 3, "seed": 42,
                              "common_union_split_projected_to_constructions": True, "C": [.01, .1, 1.]},
                "outcomes": "unchanged source-resolved measurements, censoring and 16/32/64uM thresholds",
                "membership": "intersection of archived120-model and expanded20-model disjoint cohorts; fixed across all comparisons",
                "uncertainty": "2000 component bootstrap draws conditional on fixed fits and selected source; no biological replication",
                "models": ["ESM_LR"], "external_outcomes_used_for_tuning": False}
    seal_json(destination / "protocol.json", protocol)
    positive = pd.read_csv(output / "prepared/fully_matched.csv").query("label == 1").reset_index(drop=True)
    membership = pd.read_csv(output / "membership.csv")
    by_sequence = membership.set_index("sequence").amp_index
    positive["amp_index"] = positive.sequence.map(by_sequence)
    _, candidates = reproducibility.load_amp_nonamp_frames(root / "data")
    graph = background.matching_graph(positive, candidates, "full")
    frames = {}
    for seed in EXTERNAL_SEEDS:
        for policy in EXTERNAL_POLICIES:
            derived = background.policy_seed(seed, policy)
            selected = (np.random.default_rng(derived).permutation(len(candidates))[:len(positive)]
                        if policy == "original_unmatched" else background.randomized_matching(graph, derived))
            frame = background.cohort_frame(positive, candidates, selected)
            frames[(seed, policy)] = frame
    labels = {}
    for frame in frames.values():
        for row in frame.itertuples():
            if row.sequence in labels and labels[row.sequence] != row.label:
                raise ValueError("A sequence has inconsistent labels across constructions")
            labels[row.sequence] = row.label
    sequences = sorted(labels)
    universe = pd.DataFrame({"sequence_id": [f"r{i:05d}" for i in range(len(sequences))],
                             "sequence": sequences, "label": [labels[sequence] for sequence in sequences]})
    prepared = destination / "prepared"
    primary.write_csv(prepared / "universe.csv", universe)
    (prepared / "universe.fasta").write_text("".join(f">{row.sequence_id}\n{row.sequence}\n" for row in universe.itertuples()), encoding="ascii")
    mapping = universe.set_index("sequence").sequence_id
    for (seed, policy), frame in frames.items():
        frame["sequence_id"] = frame.sequence.map(mapping)
        primary.write_csv(prepared / "cohorts" / str(seed) / f"{policy}.csv", frame)
    receipt = {"n_sequences": len(universe), "n_positives": len(positive), "n_constructions": len(frames),
               "universe_sha256": primary.digest(prepared / "universe.csv"),
               "protocol_sha256": primary.digest(destination / "protocol.json"),
               "cohort_sha256": {str(path.relative_to(destination)).replace("\\", "/"): primary.digest(path)
                                  for path in sorted((prepared / "cohorts").glob("*/*.csv"))},
               "fitting_performed": False}
    seal_json(destination / "prepared.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)
    return receipt


def external_common_prepare(root: Path, output: Path) -> dict:
    destination = output / "external"
    old_root = root / "results/bib_revision/background_robustness_20260914/prepared"
    protocol = {"expanded_protocol_sha256": primary.digest(destination / "protocol.json"),
                "baseline": "rerun original1769 constructions using independently regenerated pinned vectors",
                "vintages": ["baseline1769", "expanded1848"], "n_final_models": 40,
                "inner_splits": "one sequence70 union split projected to both vintages, both policies and all ten seeds",
                "external_membership": "intersection with archived120-model exclusions; no source-outcome changes",
                "interpretation": "joint cohort-and-background-allocation sensitivity, conditional on common split and selected sources"}
    seal_json(destination / "baseline_protocol.json", protocol)
    labels, sources = {}, {}
    frames = {}
    for vintage in ("baseline1769", "expanded1848"):
        for seed in EXTERNAL_SEEDS:
            for policy in EXTERNAL_POLICIES:
                source = ((old_root if vintage == "baseline1769" else destination / "prepared")
                          / "cohorts" / str(seed) / f"{policy}.csv")
                frame = pd.read_csv(source)
                frames[(vintage, seed, policy)] = frame
                sources[source.relative_to(root).as_posix()] = primary.digest(source)
                for row in frame.itertuples():
                    if row.sequence in labels and labels[row.sequence] != row.label:
                        raise ValueError("Vintages disagree about a training label")
                    labels[row.sequence] = row.label
    sequences = sorted(labels)
    universe = pd.DataFrame({"sequence_id": [f"c{i:05d}" for i in range(len(sequences))],
                             "sequence": sequences, "label": [labels[s] for s in sequences]})
    prepared = destination / "prepared"
    primary.write_csv(prepared / "common_universe.csv", universe)
    (prepared / "common_universe.fasta").write_text("".join(f">{r.sequence_id}\n{r.sequence}\n" for r in universe.itertuples()), encoding="ascii")
    mapping = universe.set_index("sequence").sequence_id
    for (vintage, seed, policy), frame in frames.items():
        frame["sequence_id"] = frame.sequence.map(mapping)
        primary.write_csv(prepared / "vintages" / vintage / str(seed) / f"{policy}.csv", frame)
    receipt = {"n_sequences": len(universe), "source_sha256": sources,
               "common_universe_sha256": primary.digest(prepared / "common_universe.csv"),
               "baseline_protocol_sha256": primary.digest(destination / "baseline_protocol.json"),
               "fitting_performed": False}
    seal_json(destination / "common_prepared.json", receipt)
    print(json.dumps({key: value for key, value in receipt.items() if key != "source_sha256"}, indent=2), flush=True)
    return receipt


def checked_search(query: Path, target: Path, destination: Path, threads: int, self_search: bool = False) -> pd.DataFrame:
    edges = destination / "edges.tsv"
    if not edges.exists():
        bib_alignments.search(query, target, destination, threads=threads)
    if self_search:
        primary.validate_alignment_manifest(edges, query)
        ids = set(pd.read_csv(query.with_suffix(".csv")).sequence_id)
        return primary.load_edges(edges, ids)
    assay.validate_external_alignment_manifest(edges, query, target)
    return assay.alignment_edges(edges, set(pd.read_csv(query.with_suffix(".csv")).sequence_id),
                                 set(pd.read_csv(target.with_suffix(".csv")).sequence_id))


def external_align(root: Path, output: Path, threads: int) -> dict:
    destination = output / "external"
    fasta = destination / "prepared/common_universe.fasta"
    universe = pd.read_csv(fasta.with_suffix(".csv"))
    edges = checked_search(fasta, fasta, destination / "alignments/common", threads, True)
    groups, links = primary.sequence_groups(universe.sequence_id.tolist(), edges, .7)
    splits = primary.checked_splits(universe.label.to_numpy(), groups, 3, 42, True)
    primary.validate_edge_boundaries(splits, links, len(universe))
    common = universe[["sequence_id", "label"]].assign(group=groups, fold=-1)
    for fold, (_, valid) in enumerate(splits):
        common.loc[valid, "fold"] = fold
    primary.write_csv(destination / "splits/common.csv", common)
    audits = []
    for vintage in ("baseline1769", "expanded1848"):
        for seed in EXTERNAL_SEEDS:
            for policy in EXTERNAL_POLICIES:
                frame = pd.read_csv(destination / f"prepared/vintages/{vintage}/{seed}/{policy}.csv")
                projected, _, rows = background.project_splits(frame, common)
                primary.write_csv(destination / f"splits/{vintage}/{seed}/{policy}.csv", projected)
                audits.extend({"vintage": vintage, "replicate_seed": seed, "policy": policy, **row} for row in rows)
    if not all(row["feasible"] for row in audits):
        raise ValueError("A common projected inner fold is infeasible")
    primary.write_csv(destination / "splits/audit.csv", pd.DataFrame(audits))
    original = root / assay.OUTPUT
    external_fasta = original / "prepared/universe.fasta"
    external = pd.read_csv(external_fasta.with_suffix(".csv"))
    transfer_edges = checked_search(external_fasta, fasta, destination / "alignments/external_to_common", threads)
    cohorts = assay.common_cohorts(external, universe, transfer_edges)
    archived = pd.read_csv(root / "results/bib_revision/background_assay_transfer_20260914/alignments/cohorts.csv")
    archived = archived.set_index("sequence").reindex(cohorts.sequence)
    if archived.sequence_id.isna().any():
        raise ValueError("Archived common endpoint membership is incomplete")
    cohorts["expanded_union_exact_overlap"] = cohorts.exact_overlap
    cohorts["expanded_union_sequence70_neighbor"] = cohorts.sequence70_neighbor
    cohorts["exact_overlap"] |= archived.exact_overlap.to_numpy()
    cohorts["sequence70_neighbor"] |= archived.sequence70_neighbor.to_numpy()
    cohorts["exact_disjoint"] = ~cohorts.exact_overlap
    cohorts["sequence70_disjoint"] = ~cohorts.exact_overlap & ~cohorts.sequence70_neighbor
    cohorts["component70"] = archived.component70.to_numpy()
    primary.write_csv(destination / "alignments/cohorts.csv", cohorts)
    receipt = {"status": "ready", "n_common_training_sequences": len(universe),
               "n_inner_split_projections": 40, "all_inner_splits_feasible": True,
               "n_external": len(external), "exact_disjoint": int(cohorts.exact_disjoint.sum()),
               "sequence70_disjoint": int(cohorts.sequence70_disjoint.sum()),
               "archived_sequence70_disjoint": int(archived.sequence70_disjoint.sum()),
               "n_additional_neighbor_exclusions": int((archived.sequence70_disjoint.to_numpy() & ~cohorts.sequence70_disjoint).sum()),
               "cohorts_sha256": primary.digest(destination / "alignments/cohorts.csv"),
               "common_split_sha256": primary.digest(destination / "splits/common.csv"),
               "source_binding_sha256": primary.digest(destination / "common_prepared.json")}
    seal_json(destination / "alignment_preflight.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)
    return receipt


def pinned_vector_map(vectors_path: Path) -> tuple[dict[str, np.ndarray], dict]:
    from sr_revision_pinned import verified_regenerated_vectors
    vectors, provenance = verified_regenerated_vectors()
    receipt_path = vectors_path.with_name("receipt.json")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt["status"] != "complete" or receipt["vectors_sha256"] != primary.digest(vectors_path):
        raise ValueError("Additional pinned feature receipt failed")
    if receipt["revision"] != assay.ESM_REVISION or receipt["n_inherited_historical"] != 0:
        raise ValueError("Historical or different-revision vectors entered pinned features")
    with np.load(vectors_path, allow_pickle=False) as archive:
        sequences, matrix = archive["sequences"].tolist(), archive["ESM"]
        if matrix.shape != (len(sequences), 1280) or matrix.dtype != np.float32 or not np.isfinite(matrix).all():
            raise ValueError("Additional pinned matrix has invalid shape, dtype or values")
        for sequence, vector in zip(sequences, matrix):
            if sequence in vectors and not np.array_equal(vector, vectors[sequence]):
                raise ValueError("Pinned feature sources disagree on a reused sequence")
            vectors[sequence] = vector
    return vectors, {"regenerated_source": provenance, "additional_receipt_sha256": primary.digest(receipt_path),
                     "additional_vectors_sha256": primary.digest(vectors_path), "additional_receipt": receipt}


def install_esm(output: Path, vectors_path: Path) -> dict:
    vectors, provenance = pinned_vector_map(vectors_path)
    prepared = output / "prepared"
    universe = pd.read_csv(prepared / "universe.csv")
    missing = set(universe.sequence) - set(vectors)
    if missing:
        raise ValueError(f"Missing {len(missing)} pinned internal vectors")
    matrix = np.vstack([vectors[s] for s in universe.sequence]).astype(np.float32)
    with np.load(prepared / "features.npz", allow_pickle=False) as archive:
        features = {name: archive[name] for name in archive.files}
    if "ESM" in features:
        if not np.array_equal(features["ESM"], matrix):
            raise ValueError("Installed ESM differs")
        return json.loads((output / "pinned_install.json").read_text(encoding="utf-8"))
    snapshots = output / "descriptor_snapshot"
    snapshots.mkdir(exist_ok=True)
    for name in ("features.npz", "manifest.json"):
        shutil.copy2(prepared / name, snapshots / name)
    manifest = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
    features["ESM"] = matrix
    np.savez_compressed(prepared / "features.npz", **features)
    manifest["feature_dimensions"]["ESM"] = 1280
    manifest["prepared_sha256"]["features.npz"] = primary.digest(prepared / "features.npz")
    manifest["pinned_source"] = provenance
    primary.write_json(prepared / "manifest.json", manifest)
    receipt = {"n_sequences": len(universe), "provenance": provenance,
               "previous_manifest_sha256": primary.digest(snapshots / "manifest.json"),
               "prepared_manifest_sha256": primary.digest(prepared / "manifest.json"),
               "wrapper_sha256": primary.digest(Path(__file__)), "fitting_performed": False}
    seal_json(output / "pinned_install.json", receipt)
    return receipt


def verify_external_preflight(root: Path, destination: Path) -> dict:
    preflight = json.loads((destination / "alignment_preflight.json").read_text(encoding="utf-8"))
    if preflight["status"] != "ready":
        raise ValueError("External alignment and split preflight is incomplete")
    paths = {"cohorts_sha256": "alignments/cohorts.csv", "common_split_sha256": "splits/common.csv",
             "source_binding_sha256": "common_prepared.json"}
    for key, relative in paths.items():
        if primary.digest(destination / relative) != preflight[key]:
            raise ValueError(f"External preflight artifact changed: {relative}")
    prepared = json.loads((destination / "common_prepared.json").read_text(encoding="utf-8"))
    for relative, expected in prepared["source_sha256"].items():
        if primary.digest(root / relative) != expected:
            raise ValueError(f"External source cohort changed: {relative}")
    for relative, key in [("prepared/common_universe.csv", "common_universe_sha256"),
                          ("baseline_protocol.json", "baseline_protocol_sha256")]:
        if primary.digest(destination / relative) != prepared[key]:
            raise ValueError(f"External preparation artifact changed: {relative}")
    return preflight


def external_predict(root: Path, output: Path, vectors_path: Path, threads: int) -> dict:
    destination = output / "external"
    vectors, provenance = pinned_vector_map(vectors_path)
    preflight = verify_external_preflight(root, destination)
    external = pd.read_csv(root / assay.OUTPUT / "prepared/universe.csv")
    external_matrix = np.vstack([vectors[s] for s in external.sequence]).astype(np.float32)
    context = {"provenance": provenance, "baseline_protocol_sha256": primary.digest(destination / "baseline_protocol.json"),
               "prepared_sha256": primary.digest(destination / "common_prepared.json"),
               "alignment_sha256": primary.digest(destination / "alignment_preflight.json"),
               "common_split_sha256": preflight["common_split_sha256"], "cohorts_sha256": preflight["cohorts_sha256"],
               "wrapper_sha256": primary.digest(Path(__file__)), "threads": threads, "runtime": primary.versions()}
    seal_json(destination / "training_binding.json", context)
    prediction_frames, records = [], []
    for vintage in ("baseline1769", "expanded1848"):
        for seed in EXTERNAL_SEEDS:
            for policy in EXTERNAL_POLICIES:
                source = destination / f"prepared/vintages/{vintage}/{seed}/{policy}.csv"
                frame = pd.read_csv(source)
                common = pd.read_csv(destination / "splits/common.csv")
                _, splits, audits = background.project_splits(frame, common)
                if not all(row["feasible"] for row in audits):
                    raise ValueError("Projected inner splits became infeasible")
                identity = {"vintage": vintage, "replicate_seed": seed, "policy": policy, "model": "ESM_LR"}
                job = destination / f"models/{vintage}/{seed}/{policy}"
                result_path, model_path = job / "result.json", job / "model.joblib"
                binding = {"training_binding_sha256": primary.digest(destination / "training_binding.json"),
                           "cohort_sha256": primary.digest(source), **identity}
                if result_path.exists():
                    record = json.loads(result_path.read_text(encoding="utf-8"))
                    if any(record[key] != value for key, value in binding.items()) or primary.digest(model_path) != record["model_sha256"]:
                        raise ValueError("Cached external fit changed")
                    estimator = joblib.load(model_path)
                else:
                    matrix = np.vstack([vectors[s] for s in frame.sequence]).astype(np.float32)
                    estimator, grid, _ = primary.make_model("ESM_LR", 42, threads)
                    search = GridSearchCV(estimator, grid, scoring="average_precision", cv=splits,
                                          refit=True, n_jobs=1, error_score="raise")
                    with warnings.catch_warnings(), threadpool_limits(limits=threads):
                        warnings.simplefilter("error", ConvergenceWarning)
                        search.fit(matrix, frame.label.to_numpy(dtype=int))
                    job.mkdir(parents=True, exist_ok=True)
                    estimator = search.best_estimator_
                    joblib.dump(estimator, model_path)
                    record = {**binding, "n_train": len(frame), "selected_params": search.best_params_,
                              "inner_AP": float(search.best_score_), "candidate_params": search.cv_results_["params"],
                              "candidate_mean_AP": search.cv_results_["mean_test_score"].tolist(),
                              "model_sha256": primary.digest(model_path)}
                    primary.write_json(result_path, record)
                probability = estimator.predict_proba(external_matrix)[:, 1]
                if not np.isfinite(probability).all():
                    raise ValueError("External probabilities are nonfinite")
                predicted = external.assign(probability=probability, **identity)
                prediction_frames.append(predicted)
                records.append(record)
                print(f"Transfer fitted {vintage} {seed} {policy}, innerAP={record['inner_AP']:.6f}", flush=True)
    probabilities = pd.concat(prediction_frames, ignore_index=True)
    primary.write_csv(destination / "predictions/probabilities.csv", probabilities)
    primary.write_csv(destination / "models/fit_summary.csv", pd.DataFrame(records))
    receipt = {"n_models": len(records), "n_external_sequences": len(external),
               "n_predictions": len(probabilities), "probabilities_sha256": primary.digest(destination / "predictions/probabilities.csv"),
               "training_binding_sha256": primary.digest(destination / "training_binding.json")}
    seal_json(destination / "training_completion.json", receipt)
    return receipt


def external_evaluate(root: Path, output: Path) -> dict:
    destination = output / "external"
    verify_external_preflight(root, destination)
    completion = json.loads((destination / "training_completion.json").read_text(encoding="utf-8"))
    prediction_path = destination / "predictions/probabilities.csv"
    if completion["n_models"] != 40 or completion["probabilities_sha256"] != primary.digest(prediction_path):
        raise ValueError("External prediction completion failed")
    predictions = pd.read_csv(prediction_path)
    if predictions.duplicated(["vintage", "replicate_seed", "policy", "sequence_id"]).any():
        raise ValueError("Duplicate external prediction identities")
    measurements = assay.validate_measurements(pd.read_csv(root / assay.OUTPUT / "prepared/measurements.csv", keep_default_na=False))
    cohorts = pd.read_csv(destination / "alignments/cohorts.csv")
    indices = {(vintage, seed, policy): part.set_index("sequence").probability
               for (vintage, seed, policy), part in predictions.groupby(["vintage", "replicate_seed", "policy"])}
    metrics, individual, summaries, memberships, stability = [], [], [], [], []
    for keys, source in measurements.groupby(assay_background.ENDPOINT_KEYS, sort=True, dropna=False):
        endpoint = dict(zip(assay_background.ENDPOINT_KEYS, keys))
        eligible = source.loc[source.eligible].merge(cohorts, on="sequence", validate="many_to_one")
        if len(eligible) != source.eligible.sum():
            raise ValueError("Eligible source observations lost during endpoint merge")
        for threshold in assay.THRESHOLDS:
            labeled = eligible.assign(label=assay.censoring_labels(eligible.mic_value.to_numpy(), eligible.mic_relation.to_numpy(), threshold))
            for filter_name in assay.FILTERS:
                selected = labeled.loc[labeled.label.notna() & labeled[filter_name]].copy()
                selected["label"] = selected.label.astype(int)
                descriptor = {**endpoint, "threshold_uM": threshold, "filter": filter_name, "model": "ESM_LR"}
                for vintage in ("baseline1769", "expanded1848"):
                    arrays = {policy: [] for policy in EXTERNAL_POLICIES}
                    ranked_sets = {policy: [] for policy in EXTERNAL_POLICIES}
                    for seed in EXTERNAL_SEEDS:
                        for policy in EXTERNAL_POLICIES:
                            scored = selected.assign(probability=selected.sequence.map(indices[(vintage, seed, policy)]))
                            if scored.probability.isna().any():
                                raise ValueError("Missing fixed-cohort external probability")
                            metrics.append({**descriptor, "vintage": vintage, "replicate_seed": seed,
                                            "policy": policy, **assay.scores_with_reasons(scored)})
                            arrays[policy].append(scored.probability.to_numpy(dtype=float))
                            ranking = scored.sort_values(["probability", "sequence"], ascending=[False, True], kind="stable")
                            ranked_sets[policy].append(set(ranking.head(10).sequence) if len(ranking) >= 10 else None)
                        paired = selected.assign(original_unmatched=arrays["original_unmatched"][-1], fully_matched=arrays["fully_matched"][-1])
                        individual.extend({**descriptor, "vintage": vintage, "replicate_seed": seed, **record}
                                          for record in assay.paired_component_contrast(paired, intervals=False))
                    intervals = threshold == 32 and endpoint["species"] in assay.PRIMARY_SPECIES
                    summaries.extend({**descriptor, "vintage": vintage, **record}
                                     for record in assay_background.mean_paired_contrast(selected.label.to_numpy(dtype=int),
                                         np.asarray(arrays["original_unmatched"]), np.asarray(arrays["fully_matched"]),
                                         selected.component70.to_numpy(), intervals))
                    for policy, ranked in ranked_sets.items():
                        values = [len(a & b) / len(a | b) for a, b in combinations(ranked, 2) if a is not None and b is not None]
                        stability.append({**descriptor, "vintage": vintage, "policy": policy, "n": len(selected),
                                          "top10_mean_jaccard": float(np.mean(values)) if values else None,
                                          "n_construction_pairs": len(values), "n_constructions": 10,
                                          "undefined_reason": None if values else "fewer_than_ten_labeled_observations"})
                membership = source[["measurement_id", "sequence", "eligible", "exclusion_reason"]].merge(
                    labeled[["measurement_id", "label", "component70", "exact_overlap", "sequence70_neighbor", filter_name]],
                    on="measurement_id", how="left", validate="one_to_one")
                membership["included"] = membership.eligible & membership.label.notna() & membership[filter_name].fillna(False).astype(bool)
                membership["analysis_exclusion_reason"] = np.select(
                    [~membership.eligible, membership.label.isna(), membership.exact_overlap.fillna(False).astype(bool),
                     ~membership[filter_name].fillna(False).astype(bool)],
                    ["source_ineligible", "censoring_ambiguous", "exact_training_overlap", "direct_sequence70_training_neighbor"], default="")
                for key, value in descriptor.items():
                    membership[key] = value
                memberships.append(membership.drop(columns=[filter_name]))
    directory = destination / "analysis"
    frames = {"endpoint_metrics": pd.DataFrame(metrics), "individual_contrasts": pd.DataFrame(individual),
              "construction_summary": pd.DataFrame(summaries), "endpoint_membership": pd.concat(memberships, ignore_index=True),
              "top10_stability": pd.DataFrame(stability)}
    keys = assay_background.ENDPOINT_KEYS + ["threshold_uM", "filter", "model"]
    changes = frames["construction_summary"].pivot(index=keys + ["metric"], columns="vintage", values="mean").reset_index()
    changes["expanded_minus_baseline_policy_contrast"] = changes.expanded1848 - changes.baseline1769
    defined = np.isfinite(changes.expanded1848) & np.isfinite(changes.baseline1769)
    changes["same_direction"] = pd.Series(pd.NA, index=changes.index, dtype="boolean")
    changes.loc[defined, "same_direction"] = (np.sign(changes.loc[defined, "expanded1848"]) == np.sign(changes.loc[defined, "baseline1769"]))
    changes["direction_undefined_reason"] = np.where(defined, "", "undefined_contrast_in_at_least_one_vintage")
    frames["paired_vintage_contrasts"] = changes
    utility = frames["endpoint_metrics"].groupby(keys + ["vintage", "policy"], sort=True)[["P_at_20", "AP", "AUROC"]].mean().reset_index()
    frames["fixed_budget_summary"] = utility
    for name, frame in frames.items():
        primary.write_csv(directory / f"{name}.csv", frame)
    receipt = {"status": "complete", "n_models": 40, "n_metric_rows": len(metrics),
               "n_studies": int(measurements.study_id.nunique()), "common_external_membership": True,
               "n_constructions_per_vintage_policy": 10,
               "uncertainty": "conditional component resampling; fixed constructions and source studies; no independent biological replication",
               "output_sha256": {name: primary.digest(directory / f"{name}.csv") for name in frames},
               "training_completion_sha256": primary.digest(destination / "training_completion.json")}
    seal_json(destination / "evaluation_completion.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)
    return receipt


def summarize(root: Path, output: Path) -> dict:
    runs = [path for path in (output / "runs").iterdir() if (path / "fold_metrics.csv").exists()]
    if not runs:
        raise ValueError("No completed nested run to summarize")
    tables = []
    for run in runs:
        tables.append(pd.read_csv(run / "fold_metrics.csv").assign(run=run.name))
    folds = pd.concat(tables, ignore_index=True)
    key = ["policy", "scheme", "seed", "model", "fold"]
    if folds.duplicated(key).any():
        raise ValueError("Duplicate nested evaluations")
    intended_models = {"covariates_LR", "descriptors35_LR", "ESM_LR"}
    observed_models = set(folds.model.unique())
    if not observed_models.issubset(intended_models):
        raise ValueError("Unexpected model in expanded internal comparison")
    expected = {(policy, scheme, seed, model, fold)
                for policy in primary.POLICIES for scheme in SCHEMES for seed in SEEDS
                for model in sorted(folds.model.unique()) for fold in range(5)}
    if set(folds[key].itertuples(index=False, name=None)) != expected:
        raise ValueError("A requested model has incomplete nested evaluations")
    seeds = pd.concat([pd.read_csv(run / "seed_metrics.csv").assign(run=run.name) for run in runs], ignore_index=True)
    if not seeds.complete.all() or seeds.smoke.any() or seeds.duplicated(["policy", "scheme", "seed", "model"]).any():
        raise ValueError("Incomplete or duplicate seed evaluations")
    summary = seeds.groupby(["policy", "scheme", "model"])[["AP", "AUROC"]].agg(["mean", "std", "size"])
    summary.columns = ["_".join(column) for column in summary.columns]
    primary.write_csv(output / "internal_summary.csv", summary.reset_index())
    original = pd.read_csv(root / "results/bib_revision/report/fold_metrics.csv") if (root / "results/bib_revision/report/fold_metrics.csv").exists() else None
    verification = json.loads((output / "matching_verification.json").read_text(encoding="utf-8"))
    receipt = {"status": "internal_complete" if len(folds) == 540 and observed_models == intended_models else "controls_complete_pinned_analyses_pending",
               "matching": verification, "nested_evaluations": len(folds), "expected_nested_evaluations": 540,
               "models_completed": sorted(folds.model.unique()), "intended_models": sorted(intended_models),
               "protocol_sha256": primary.digest(output / "protocol.json"),
               "summary_sha256": primary.digest(output / "internal_summary.csv"),
               "outputs_sha256": {name: primary.digest(output / name) for name in
                   ["internal_summary.csv", "group_summary.csv", "matching_verification.json", "membership.csv"]},
               "run_outputs_sha256": {path.relative_to(output).as_posix(): primary.digest(path)
                   for run in runs for path in run.iterdir() if path.is_file() and path.suffix in {".csv", ".json"}},
               "completed_utc": datetime.now(timezone.utc).isoformat(),
               "interpretation": PROTOCOL["interpretation"], "original_report_found": original is not None}
    primary.write_json(output / "analysis_receipt.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "align", "internal", "install-esm", "external-prepare", "external-common-prepare", "external-align", "external-predict", "external-evaluate", "summarize"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--vectors", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.root, args.output)
    elif args.command == "align":
        print(json.dumps(align(args.output, args.threads), indent=2))
    elif args.command == "internal":
        internal(args.output, args.threads, args.models)
    elif args.command == "external-prepare":
        external_prepare(args.root, args.output)
    elif args.command == "external-common-prepare":
        external_common_prepare(args.root, args.output)
    elif args.command == "external-align":
        external_align(args.root, args.output, args.threads)
    elif args.command == "external-predict":
        if args.vectors is None:
            parser.error("external-predict requires --vectors")
        external_predict(args.root, args.output, args.vectors, args.threads)
    elif args.command == "external-evaluate":
        external_evaluate(args.root, args.output)
    elif args.command == "install-esm":
        if args.vectors is None:
            parser.error("install-esm requires --vectors")
        install_esm(args.output, args.vectors)
    else:
        summarize(args.root, args.output)


if __name__ == "__main__":
    main()
