"""Incidence-preserving background reuse diagnostic on newly common folds."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GridSearchCV
from threadpoolctl import threadpool_limits

import bib_alignments
import bib_assay_transfer as assay
import bib_background_robustness as bg
import bib_benchmark as primary
import bib_external_evaluation as external

ROOT = primary.ROOT
BG = Path("results/bib_revision/background_robustness_20260914")
OUT = Path("results/bib_revision/reuse_control_20261011")
PROTOCOL = Path("docs/bib_revision/reuse_control_protocol_20261011.md")
SEEDS = tuple(range(1042, 1052))
MAP_SEEDS = (21011, 21012, 21013)
CONDITIONS = ("original_unmatched", "fully_matched", *(f"reuse_random_{s}" for s in MAP_SEEDS))
STAGES = ("prepare", "align", "features", "train", "analyze")


def remap_incidence(draws: list[list[str]], candidates: list[str], seed: int) -> tuple[list[list[str]], dict[str, str]]:
    """Randomly relabel incidence columns while preserving every intersection."""
    if not draws or len(candidates) != len(set(candidates)):
        raise ValueError("Need draws and unique candidate identities")
    if any(len(d) != len(set(d)) for d in draws):
        raise ValueError("Duplicate sequence within a construction")
    columns = sorted(set().union(*map(set, draws)))
    if not set(columns).issubset(candidates):
        raise ValueError("Observed backgrounds absent from the eligible pool")
    selected = np.random.default_rng(seed).permutation(len(candidates))[:len(columns)]
    mapping = dict(zip(columns, (candidates[i] for i in selected)))
    return [[mapping[s] for s in draw] for draw in draws], mapping


def source_paths(root: Path) -> list[Path]:
    names = [PROTOCOL, BG / "prepared/candidate_pool.csv", BG / "prepared/fixed_positives.csv",
             assay.OUTPUT / "prepared/measurements.csv", assay.OUTPUT / "prepared/universe.csv",
             assay.OUTPUT / "prepared/universe.fasta", assay.OUTPUT / "alignments/external/edges.tsv"]
    names += [BG / f"prepared/cohorts/{s}/{p}.csv" for s in SEEDS for p in CONDITIONS[:2]]
    names += [Path(f"code/{n}.py") for n in ("bib_reuse_control", "bib_benchmark", "bib_background_robustness",
              "bib_assay_transfer", "bib_external_evaluation", "bib_alignments")]
    return [root / p for p in names]


def binding(root: Path, output: Path) -> dict:
    value = {"source_sha256": bg.output_hashes(root, source_paths(root)), "runtime": primary.versions(),
             "conditions": CONDITIONS, "seeds": SEEDS, "mapping_seeds": MAP_SEEDS}
    bg.immutable_json(output / "protocol_binding.json", value)
    return value


def stage_done(root: Path, output: Path, stage: str) -> bool:
    binding(root, output)
    for previous in STAGES[:STAGES.index(stage)]:
        verify_stage(output, previous)
    if (output / f"{stage}_receipt.json").exists():
        verify_stage(output, stage)
        return True
    return False


def verify_stage(output: Path, stage: str) -> dict:
    value = bg.read_json(output / f"{stage}_receipt.json")
    dependencies = {s: primary.digest(output / f"{s}_receipt.json") for s in STAGES[:STAGES.index(stage)]}
    if value.get("binding_sha256") != primary.digest(output / "protocol_binding.json") or value.get("dependencies") != dependencies or value.get("status") != "complete":
        raise ValueError(f"Changed {stage} dependency binding")
    bg.verify_hashes(output, value["output_sha256"])
    return value


def seal(output: Path, stage: str, files: list[Path], **metadata) -> dict:
    value = {"status": "complete", "binding_sha256": primary.digest(output / "protocol_binding.json"),
             "dependencies": {s: primary.digest(output / f"{s}_receipt.json") for s in STAGES[:STAGES.index(stage)]},
             "output_sha256": bg.output_hashes(output, files), **metadata}
    bg.immutable_json(output / f"{stage}_receipt.json", value)
    return verify_stage(output, stage)


def prepare(root: Path, output: Path) -> dict:
    if stage_done(root, output, "prepare"):
        return verify_stage(output, "prepare")
    pool = pd.read_csv(root / BG / "prepared/candidate_pool.csv")
    positive = pd.read_csv(root / BG / "prepared/fixed_positives.csv")
    bg.validate_pools(positive, pool)
    if len(positive) != 1769 or len(pool) != 35861:
        raise ValueError("Historical pool size changed")
    frames, draws, files = {}, {}, []
    for condition in CONDITIONS[:2]:
        for seed in SEEDS:
            frame = pd.read_csv(root / BG / f"prepared/cohorts/{seed}/{condition}.csv")
            if frame.loc[frame.label.eq(1), "sequence"].tolist() != positive.sequence.tolist():
                raise ValueError("Fixed positive order differs")
            draws[condition, seed] = frame.loc[frame.label.eq(0), "sequence"].tolist()
            frames[condition, seed] = frame[["sequence", "label"]].copy()
    full_draws = [draws["fully_matched", s] for s in SEEDS]
    if len(set().union(*map(set, full_draws))) != 5481:
        raise ValueError("Full matched incidence union changed")
    for mapping_seed in MAP_SEEDS:
        remapped, mapping = remap_incidence(full_draws, pool.sequence.tolist(), mapping_seed)
        condition = f"reuse_random_{mapping_seed}"
        path = output / f"prepared/mapping_{mapping_seed}.csv"
        bg.immutable_csv(path, pd.DataFrame(mapping.items(), columns=["original_sequence", "remapped_sequence"]))
        files.append(path)
        for seed, draw in zip(SEEDS, remapped):
            draws[condition, seed] = draw
            frames[condition, seed] = pd.DataFrame({"sequence": positive.sequence.tolist() + draw,
                                                   "label": [1] * len(positive) + [0] * len(draw)})
    sequences = sorted(set().union(*(set(f.sequence) for f in frames.values())))
    universe = pd.DataFrame({"sequence_id": [f"r{i:05d}" for i in range(len(sequences))], "sequence": sequences})
    universe["label"] = universe.sequence.isin(set(positive.sequence)).astype(int)
    index = {s: i for i, s in enumerate(sequences)}
    for (condition, seed), frame in frames.items():
        frame["universe_index"] = frame.sequence.map(index)
        frame["sequence_id"] = frame.universe_index.map(lambda i: f"r{i:05d}")
        path = output / f"prepared/cohorts/{condition}/{seed}.csv"
        bg.immutable_csv(path, frame)
        files.append(path)
    overlap, covariates = [], []
    for condition in CONDITIONS:
        for a, b in combinations(SEEDS, 2):
            left, right = set(draws[condition, a]), set(draws[condition, b])
            intersection = len(left & right)
            if condition.startswith("reuse_") and intersection != len(set(draws["fully_matched", a]) & set(draws["fully_matched", b])):
                raise AssertionError("Incidence intersection not preserved")
            overlap.append({"condition": condition, "left": a, "right": b, "intersection": intersection,
                            "overlap_fraction": intersection / len(positive), "jaccard": intersection / len(left | right)})
        for seed in SEEDS:
            selected = pool.set_index("sequence").loc[draws[condition, seed]]
            for cov in ("length", "net_charge", "mean_hydrophobicity"):
                covariates.append({"condition": condition, "seed": seed, "covariate": cov,
                                   "background_mean": selected[cov].mean(), "background_sd": selected[cov].std(),
                                   "positive_mean": positive[cov].mean(), "positive_sd": positive[cov].std()})
    for name, frame in [("universe", universe), ("background_overlap", pd.DataFrame(overlap)), ("covariates", pd.DataFrame(covariates))]:
        path = output / f"prepared/{name}.csv"
        bg.immutable_csv(path, frame)
        files.append(path)
    fasta = output / "prepared/universe.fasta"
    bg.immutable_bytes(fasta, "".join(f">{r.sequence_id}\n{r.sequence}\n" for r in universe.itertuples()).encode("ascii"))
    files.append(fasta)
    return seal(output, "prepare", files, n_training_union=len(universe), n_cohorts=len(frames))


def run_alignment(query: Path, target: Path, destination: Path) -> None:
    manifest = destination / "manifest.json"
    if manifest.exists():
        external.validate_external_alignment_manifest(destination / "edges.tsv", query, target)
        record = bg.read_json(manifest)
        if primary.digest(destination / "raw_alignments.tsv") != record["raw_sha256"]:
            raise ValueError("Raw alignment changed")
    else:
        bib_alignments.search(query, target, destination, threads=4)


def align(root: Path, output: Path) -> dict:
    if stage_done(root, output, "align"):
        return verify_stage(output, "align")
    fasta = output / "prepared/universe.fasta"
    run_alignment(fasta, fasta, output / "alignments/training")
    universe = pd.read_csv(output / "prepared/universe.csv")
    edges = primary.load_edges(output / "alignments/training/edges.tsv", set(universe.sequence_id))
    groups, links = primary.sequence_groups(universe.sequence_id.tolist(), edges, .7)
    splits = primary.checked_splits(universe.label.to_numpy(), groups, 3, 42, True)
    primary.validate_edge_boundaries(splits, links, len(universe))
    common = universe[["sequence_id", "label"]].assign(group=groups, fold=-1)
    for fold, (_, valid) in enumerate(splits):
        common.loc[valid, "fold"] = fold
    files = []
    common_path = output / "splits/common.csv"
    bg.immutable_csv(common_path, common)
    files.append(common_path)
    audits = []
    for condition in CONDITIONS:
        for seed in SEEDS:
            frame = pd.read_csv(output / f"prepared/cohorts/{condition}/{seed}.csv")
            projected, _, audit = bg.project_splits(frame, common)
            if not all(row["feasible"] for row in audit):
                raise ValueError(f"Infeasible projected folds: {condition} {seed}")
            path = output / f"splits/{condition}/{seed}.csv"
            bg.immutable_csv(path, projected)
            files.append(path)
            audits += [{"condition": condition, "seed": seed, **row} for row in audit]
    ext = pd.read_csv(root / assay.OUTPUT / "prepared/universe.csv")
    run_alignment(root / assay.OUTPUT / "prepared/universe.fasta", fasta, output / "alignments/external")
    ext_edges = assay.alignment_edges(output / "alignments/external/edges.tsv", set(ext.sequence_id), set(universe.sequence_id))
    cohorts = external.common_cohorts(ext, universe, ext_edges)
    ee = assay.alignment_edges(root / assay.OUTPUT / "alignments/external/edges.tsv", set(ext.sequence_id), set(ext.sequence_id), True)
    cohorts["component70"], _ = primary.sequence_groups(ext.sequence_id.tolist(), ee, .7)
    for name, frame in [("cohorts", cohorts), ("fold_audit", pd.DataFrame(audits))]:
        path = output / f"alignments/{name}.csv"
        bg.immutable_csv(path, frame)
        files.append(path)
    for kind in ("training", "external"):
        files += [output / f"alignments/{kind}/{n}" for n in ("manifest.json", "edges.tsv", "raw_alignments.tsv")]
    return seal(output, "align", files, n_groups=int(len(set(groups))), largest_group=int(np.bincount(groups).max()),
                n_external_retained=int(cohorts.sequence70_disjoint.sum()), n_external_total=len(ext))


def features(root: Path, output: Path) -> dict:
    if stage_done(root, output, "features"):
        return verify_stage(output, "features")
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError("Frozen experiment requires CUDA")
    torch.set_num_threads(4)
    snapshot = Path(snapshot_download(external.ESM_MODEL, revision=external.ESM_REVISION,
                    allow_patterns=["config.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt", "model.safetensors"]))
    if snapshot.name != external.ESM_REVISION:
        raise ValueError("ESM revision is not the frozen revision")
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    model = AutoModel.from_pretrained(str(snapshot), local_files_only=True).float().eval().to("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    training = pd.read_csv(output / "prepared/universe.csv")
    ext = pd.read_csv(root / assay.OUTPUT / "prepared/universe.csv")
    sequences = sorted(set(training.sequence) | set(ext.sequence))
    metadata = {"model": external.ESM_MODEL, "revision": external.ESM_REVISION, "all_vectors_regenerated": True,
                "inherited_vectors": 0, "n_sequences": len(sequences), "dtype": "float32", "tf32": False,
                "pooling": "mean_residues_excluding_BOS_EOS_padding", "batch_size": 4,
                "torch": torch.__version__, "transformers": transformers.__version__, "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0), "assets_sha256": {p.name: primary.digest(p) for p in snapshot.iterdir() if p.is_file()}}
    context_hash = primary.object_digest(metadata)
    bg.immutable_json(output / "features/embedding_metadata.json", metadata)
    matrix = np.empty((len(sequences), 1280), dtype=np.float32)
    chunks = output / f"features/chunks/{context_hash[:16]}"
    chunks.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(sequences), 4):
        batch = sequences[start:start + 4]
        path = chunks / f"{start:06d}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as cache:
                if cache["sequences"].tolist() != batch:
                    raise ValueError("Embedding chunk sequence drift")
                vectors = cache["ESM"]
        else:
            encoded = tokenizer(batch, padding=True, truncation=False, return_tensors="pt")
            if encoded["attention_mask"].sum(dim=1).tolist() != [len(s) + 2 for s in batch]:
                raise ValueError("Residue tokenization changed")
            encoded = {k: v.to("cuda") for k, v in encoded.items()}
            with torch.inference_mode():
                hidden = model(**encoded).last_hidden_state
                vectors = external.mean_pool_residues(hidden, encoded["attention_mask"]).cpu().numpy().astype(np.float32)
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, sequences=np.asarray(batch), ESM=vectors)
            temporary.replace(path)
        if vectors.shape != (len(batch), 1280) or not np.isfinite(vectors).all():
            raise ValueError("Invalid ESM chunk")
        matrix[start:start + len(batch)] = vectors
        if start % 2000 == 0:
            print(f"Regenerated ESM {start}/{len(sequences)}", flush=True)
    indices = {s: i for i, s in enumerate(sequences)}
    files = [output / "features/embedding_metadata.json"]
    for name, frame in [("training", training), ("external", ext)]:
        path = output / f"features/{name}.npz"
        with path.open("wb") as handle:
            np.savez_compressed(handle, sequences=frame.sequence.to_numpy(dtype=str), ESM=matrix[[indices[s] for s in frame.sequence]])
        files.append(path)
    return seal(output, "features", files, n_vectors=len(sequences), all_regenerated=True)


def train(root: Path, output: Path) -> dict:
    if stage_done(root, output, "train"):
        return verify_stage(output, "train")
    common = pd.read_csv(output / "splits/common.csv")
    universe = pd.read_csv(output / "prepared/universe.csv")
    ext = pd.read_csv(root / assay.OUTPUT / "prepared/universe.csv")
    matrices = {}
    for name, frame in [("training", universe), ("external", ext)]:
        with np.load(output / f"features/{name}.npz", allow_pickle=False) as archive:
            if archive["sequences"].tolist() != frame.sequence.tolist():
                raise ValueError("Feature sequence order changed")
            matrices[name] = archive["ESM"]
    files, predictions, inventory = [], [], []
    for condition in CONDITIONS:
        for seed in SEEDS:
            job = output / f"models/{condition}/{seed}"
            job.mkdir(parents=True, exist_ok=True)
            fingerprint = primary.object_digest({s: primary.digest(output / f"{s}_receipt.json") for s in STAGES[:3]})
            if (job / "receipt.json").exists():
                receipt = bg.read_json(job / "receipt.json")
                if receipt["fingerprint"] != fingerprint:
                    raise ValueError("Fit dependency changed")
                bg.verify_hashes(job, receipt["output_sha256"])
            else:
                frame = pd.read_csv(output / f"prepared/cohorts/{condition}/{seed}.csv")
                _, splits, audit = bg.project_splits(frame, common)
                if not all(r["feasible"] for r in audit):
                    raise ValueError("Infeasible fit")
                estimator, grid, _ = primary.make_model("ESM_LR", 42, 4)
                search = GridSearchCV(estimator, grid, cv=splits, scoring="average_precision", refit=True, n_jobs=1, error_score="raise")
                start = time.perf_counter()
                with warnings.catch_warnings(), threadpool_limits(limits=4):
                    warnings.simplefilter("error", ConvergenceWarning)
                    search.fit(matrices["training"][frame.universe_index.to_numpy(dtype=int)], frame.label.to_numpy(dtype=int))
                    probabilities = search.predict_proba(matrices["external"])[:, list(search.classes_).index(1)]
                if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
                    raise ValueError("Invalid external probabilities")
                joblib.dump(search.best_estimator_, job / "model.joblib", compress=3)
                bg.immutable_csv(job / "predictions.csv", ext.assign(condition=condition, replicate_seed=seed, probability=probabilities))
                bg.immutable_json(job / "result.json", {"condition": condition, "replicate_seed": seed, "C": search.best_params_["model__C"],
                    "inner_AP": search.best_score_, "candidate_mean_AP": search.cv_results_["mean_test_score"].tolist(),
                    "fit_seconds": time.perf_counter() - start})
                bg.immutable_json(job / "receipt.json", {"fingerprint": fingerprint, "output_sha256": bg.output_hashes(job, [job / n for n in ("model.joblib", "predictions.csv", "result.json")])})
                print(f"Fit {condition} {seed}: {search.best_score_:.6f}", flush=True)
            predictions.append(pd.read_csv(job / "predictions.csv"))
            inventory.append(bg.read_json(job / "result.json"))
            files += [job / n for n in ("model.joblib", "predictions.csv", "result.json", "receipt.json")]
    for name, frame in [("probabilities", pd.concat(predictions, ignore_index=True)), ("training_inventory", pd.DataFrame(inventory))]:
        path = output / f"predictions/{name}.csv"
        bg.immutable_csv(path, frame)
        files.append(path)
    return seal(output, "train", files, n_models=len(inventory))


def analyze(root: Path, output: Path) -> dict:
    if stage_done(root, output, "analyze"):
        return verify_stage(output, "analyze")
    measurements = pd.read_csv(root / assay.OUTPUT / "prepared/measurements.csv")
    measurements = measurements.loc[measurements.species.isin(assay.PRIMARY_SPECIES)]
    cohorts = pd.read_csv(output / "alignments/cohorts.csv")
    predictions = pd.read_csv(output / "predictions/probabilities.csv")
    indices = {(c, int(s)): f.set_index("sequence").probability for (c, s), f in predictions.groupby(["condition", "replicate_seed"])}
    keys = ["study_id", "assay_id", "species", "strain"]
    rows, memberships, stability = [], [], []
    for key, source in measurements.groupby(keys, sort=True, dropna=False):
        endpoint = dict(zip(keys, key))
        eligible = source.loc[source.eligible].merge(cohorts, on="sequence", validate="many_to_one")
        eligible["label"] = assay.censoring_labels(eligible.mic_value.to_numpy(), eligible.mic_relation.to_numpy(), 32.)
        selected = eligible.loc[eligible.label.notna() & eligible.sequence70_disjoint].sort_values("sequence").copy()
        if selected.sequence.duplicated().any():
            raise ValueError("Duplicate sequence in endpoint")
        y = selected.label.to_numpy(dtype=int)
        counts = {"n": len(y), "n_positive": int(y.sum()), "n_negative": int(len(y) - y.sum()), "n_components": selected.component70.nunique()}
        memberships.append(selected.assign(**endpoint))
        for condition in CONDITIONS:
            ranks = {}
            for seed in SEEDS:
                p = selected.sequence.map(indices[condition, seed]).to_numpy(dtype=float)
                if not np.isfinite(p).all():
                    raise ValueError("Missing paired prediction")
                order = np.lexsort((selected.sequence.to_numpy(dtype=str), -p))
                ranks[seed] = (p, order)
                row = {**endpoint, **counts, "condition": condition, "replicate_seed": seed,
                       "AP": average_precision_score(y, p) if len(set(y)) == 2 else np.nan}
                for k in (10, 20):
                    row[f"P_at_{k}"] = float(y[order[:k]].mean()) if len(y) >= k else np.nan
                    row[f"budget_{k}_ranking_informative"] = len(y) > k and len(set(y)) == 2
                rows.append(row)
            for a, b in combinations(SEEDS, 2):
                p, left = ranks[a]
                q, right = ranks[b]
                row = {**endpoint, **counts, "condition": condition, "left": a, "right": b,
                       "Spearman": float(spearmanr(p, q).statistic) if len(y) > 1 and len(set(p)) > 1 and len(set(q)) > 1 else np.nan}
                for k in (10, 20):
                    lset, rset = set(left[:k]), set(right[:k])
                    row[f"Jaccard_{k}"] = len(lset & rset) / len(lset | rset) if len(y) > k else np.nan
                stability.append(row)
    metrics = pd.DataFrame(rows)
    summaries = metrics.groupby(keys + ["condition"], dropna=False, sort=True).agg(
        n=("n", "first"), n_positive=("n_positive", "first"), n_negative=("n_negative", "first"), n_components=("n_components", "first"),
        mean_AP=("AP", "mean"), mean_P_at_10=("P_at_10", "mean"), mean_P_at_20=("P_at_20", "mean")).reset_index()
    reference = metrics.loc[metrics.condition.eq("original_unmatched"), keys + ["replicate_seed", "AP", "P_at_10", "P_at_20"]]
    paired = metrics.merge(reference, on=keys + ["replicate_seed"], suffixes=("", "_reference"), validate="many_to_one")
    for metric in ("AP", "P_at_10", "P_at_20"):
        paired[f"delta_{metric}"] = paired[metric] - paired[f"{metric}_reference"]
    contrasts = paired.groupby(keys + ["condition"], dropna=False).agg(**{f"mean_delta_{m}": (f"delta_{m}", "mean") for m in ("AP", "P_at_10", "P_at_20")}).reset_index()
    summaries = summaries.merge(contrasts, on=keys + ["condition"], validate="one_to_one")
    stability_frame = pd.DataFrame(stability)
    stability_summary = stability_frame.groupby(keys + ["condition"], dropna=False).agg(
        n=("n", "first"), mean_Spearman=("Spearman", "mean"), mean_Jaccard_10=("Jaccard_10", "mean"), mean_Jaccard_20=("Jaccard_20", "mean")).reset_index()
    files = []
    for name, frame in [("per_construction", metrics), ("endpoint_summary", summaries), ("paired_contrasts", paired),
                        ("endpoint_membership", pd.concat(memberships, ignore_index=True)), ("stability_pairs", stability_frame), ("stability_summary", stability_summary)]:
        path = output / f"analysis/{name}.csv"
        bg.immutable_csv(path, frame)
        files.append(path)
    return seal(output, "analyze", files, endpoints=int(summaries[keys].drop_duplicates().shape[0]),
                interpretation="descriptive_post_hoc_diagnostic_no_independent_biological_replication")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=[*STAGES, "all", "verify"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output.resolve() if args.output else root / OUT
    if output == root or output == root / BG or output == root / assay.OUTPUT:
        raise ValueError("New experiment requires a separate output directory")
    commands = STAGES if args.command in ("all", "verify") else (args.command,)
    for command in commands:
        result = verify_stage(output, command) if args.command == "verify" else globals()[command](root, output)
        if args.command == "verify":
            binding(root, output)
        print(json.dumps({k: v for k, v in result.items() if k not in {"output_sha256", "dependencies"}}, default=str), flush=True)


if __name__ == "__main__":
    main()
