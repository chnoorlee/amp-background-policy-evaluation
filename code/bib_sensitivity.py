"""Post-hoc paired-component and identity-threshold sensitivity, with fixed nested CV."""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from threadpoolctl import threadpool_limits

import bib_benchmark as primary


ROOT = Path(__file__).resolve().parents[1]
MODELS = ("covariates_LR", "ESM_LR")
SEEDS = (42, 43, 44)
SETTINGS = {"outer_folds": 5, "inner_folds": 3, "coverage": 0.8,
            "C": [0.01, 0.1, 1.0], "primary_run": "3f8be24a7267496e"}
COMBINATIONS = [(policy, f"sequence{level}", level / 100, False)
                for policy in primary.POLICIES for level in (60, 80)] + [
    ("fully_matched", "pair_only", None, True),
    ("fully_matched", "sequence70_pair", 0.7, True),
    ("fully_matched", "sequence40_pair", 0.4, True),
]


def pair_links(frame: pd.DataFrame, pairs: pd.DataFrame) -> np.ndarray:
    required = {"pair_id", "amp_sequence", "nonamp_sequence"}
    if not required.issubset(pairs) or "pair_id" not in frame:
        raise ValueError("Missing archived pair metadata")
    if pairs[list(required)].isna().any().any() or frame.pair_id.isna().any():
        raise ValueError("Missing pair identifiers or sequences")
    if pairs.pair_id.duplicated().any() or pairs.amp_sequence.duplicated().any() or pairs.nonamp_sequence.duplicated().any():
        raise ValueError("Pair metadata is not one-to-one")
    if frame.sequence.duplicated().any() or frame.sequence_id.duplicated().any():
        raise ValueError("Prepared sequences and identifiers must be unique")
    if len(frame) != 2 * len(pairs) or set(frame.pair_id) != set(pairs.pair_id):
        raise ValueError("Pair metadata does not cover the full cohort")
    links = []
    indexed = frame.reset_index(drop=True).reset_index().set_index("sequence")
    for row in pairs.itertuples():
        if row.amp_sequence not in indexed.index or row.nonamp_sequence not in indexed.index:
            raise ValueError("Archived pair sequence missing from prepared cohort")
        positive, background = indexed.loc[row.amp_sequence], indexed.loc[row.nonamp_sequence]
        if positive.label != 1 or background.label != 0:
            raise ValueError("Each pair must contain one positive and one background")
        if positive.pair_id != row.pair_id or background.pair_id != row.pair_id:
            raise ValueError("Archived and prepared pair identifiers disagree")
        links.append([int(positive["index"]), int(background["index"])])
    return np.asarray(links, dtype=int).reshape(-1, 2)


def union_groups(n_rows: int, *edge_sets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    links = np.concatenate(edge_sets, axis=0) if edge_sets else np.empty((0, 2), dtype=int)
    if links.ndim != 2 or links.shape[1] != 2 or not np.issubdtype(links.dtype, np.integer):
        raise ValueError("Component links must be integer index pairs")
    if len(links) and (links.min() < 0 or links.max() >= n_rows):
        raise ValueError("Component link index outside cohort")
    graph = coo_matrix((np.ones(len(links), dtype=np.int8), (links[:, 0], links[:, 1])),
                       shape=(n_rows, n_rows)).tocsr()
    _, groups = connected_components(graph, directed=False)
    return groups, links


def fold_attempt(labels: np.ndarray, groups: np.ndarray, folds: int, seed: int) -> tuple[list, list, list]:
    errors, audit = [], []
    if len(np.unique(groups)) < folds:
        return [], [{"reason": "insufficient_groups", "n_groups": int(len(np.unique(groups))), "folds": folds}], []
    splits = list(StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(
        np.zeros(len(labels)), labels, groups))
    visits = np.zeros(len(labels), dtype=int)
    for fold, (train, test) in enumerate(splits):
        visits[test] += 1
        record = {"fold": fold, "n_train": len(train), "n_test": len(test),
                  "train_positive": int(labels[train].sum()), "test_positive": int(labels[test].sum()),
                  "test_prevalence": float(labels[test].mean()) if len(test) else None,
                  "train_groups": len(np.unique(groups[train])), "test_groups": len(np.unique(groups[test]))}
        audit.append(record)
        if len(np.unique(labels[train])) != 2 or len(np.unique(labels[test])) != 2:
            errors.append({"reason": "single_class_or_empty_fold", **record})
        if set(groups[train]).intersection(groups[test]):
            raise AssertionError("Component crossed a fold boundary")
    if not np.all(visits == 1):
        raise AssertionError("Split did not partition all rows exactly once")
    return splits, errors, audit


def nested_plan(frame: pd.DataFrame, groups: np.ndarray, links: np.ndarray, seed: int,
                outer_folds: int = 5, inner_folds: int = 3) -> dict:
    labels = frame.label.to_numpy(dtype=int)
    outer, errors, audit = fold_attempt(labels, groups, outer_folds, seed)
    all_errors = [{"stage": "outer", **error} for error in errors]
    inner, inner_records, inner_audit = {}, [], []
    outer_frame = frame[["sequence_id", "label"]].copy()
    outer_frame["group"] = groups
    outer_frame["fold"] = -1
    if outer:
        primary.validate_edge_boundaries(outer, links, len(frame))
    for fold, (train, test) in enumerate(outer):
        outer_frame.loc[test, "fold"] = fold
        splits, failures, nested_audit = fold_attempt(labels[train], groups[train], inner_folds, seed + 1000 + fold)
        inner[fold] = splits
        all_errors.extend({"stage": "inner", "outer_fold": fold, **error} for error in failures)
        inner_audit.extend({"outer_fold": fold, **record} for record in nested_audit)
        local = np.full(len(frame), -1, dtype=int)
        local[train] = np.arange(len(train))
        selected = links[(local[links[:, 0]] >= 0) & (local[links[:, 1]] >= 0)]
        if splits:
            primary.validate_edge_boundaries(splits, local[selected], len(train))
        nested_frame = frame.iloc[train][["sequence_id", "label"]].copy()
        nested_frame["group"] = groups[train]
        nested_frame["outer_fold"] = fold
        nested_frame["inner_fold"] = -1
        for inner_fold, (_, valid) in enumerate(splits):
            nested_frame.loc[nested_frame.index[valid], "inner_fold"] = inner_fold
        inner_records.append(nested_frame)
    return {"outer": outer, "inner": inner, "errors": all_errors, "outer_audit": audit,
            "inner_audit": inner_audit, "outer_frame": outer_frame,
            "inner_frame": pd.concat(inner_records, ignore_index=True) if inner_records else pd.DataFrame(
                columns=["sequence_id", "label", "group", "outer_fold", "inner_fold"]),
            "feasible": not all_errors}


def validate_cached_job(job_dir: Path, fingerprint: str, identity: dict,
                        expected: pd.DataFrame) -> dict | None:
    result_path, prediction_path = job_dir / "result.json", job_dir / "predictions.csv"
    if not result_path.exists():
        return None
    record = json.loads(result_path.read_text(encoding="utf-8"))
    if record.get("fingerprint") != fingerprint or any(record.get(key) != value for key, value in identity.items()):
        raise ValueError(f"Cached identity mismatch: {job_dir}")
    if not prediction_path.exists() or primary.digest(prediction_path) != record.get("predictions_sha256"):
        raise ValueError(f"Cached prediction hash mismatch: {job_dir}")
    predictions = pd.read_csv(prediction_path)
    columns = ["sequence_id", "label", "group", "fold"]
    try:
        pd.testing.assert_frame_equal(
            predictions[columns].reset_index(drop=True),
            expected[columns].reset_index(drop=True),
            check_dtype=False,
            check_exact=True,
        )
    except AssertionError as error:
        raise ValueError(f"Cached membership or label mismatch: {job_dir}") from error
    measured = primary.metrics(predictions.label.to_numpy(), predictions.probability.to_numpy())
    if any(not np.isclose(value, record["metrics"][key], rtol=1e-7, atol=1e-9) for key, value in measured.items()):
        raise ValueError(f"Cached metric mismatch: {job_dir}")
    return record


def validate_completed_run(run_dir: Path, fingerprint: str) -> bool:
    completion_path = run_dir / "completion.json"
    if not completion_path.exists():
        return False
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("fingerprint") != fingerprint:
        raise ValueError(f"Completed run fingerprint mismatch: {run_dir}")
    hashes = completion.get("output_sha256")
    if completion.get("status") not in {"complete", "complete_all_infeasible"} or not isinstance(hashes, dict) or not hashes:
        raise ValueError(f"Completed run lacks an output integrity record: {run_dir}")
    if "manifest.json" not in hashes:
        raise ValueError(f"Completed run lacks a manifest hash: {run_dir}")
    for name, expected_hash in hashes.items():
        path = run_dir / name
        if not path.resolve().is_relative_to(run_dir.resolve()) or not path.is_file() or primary.digest(path) != expected_hash:
            raise ValueError(f"Completed output hash mismatch: {path}")
    return True


def evaluate_job(run_dir: Path, fingerprint: str, frame: pd.DataFrame, groups: np.ndarray,
                 features: dict, plan: dict, identity: dict, threads: int) -> dict:
    if not plan["feasible"]:
        raise ValueError("Cannot evaluate an infeasible fixed nested split")
    train, test = plan["outer"][identity["fold"]]
    prediction = frame.iloc[test][["sequence_id", "label"]].copy()
    prediction["group"], prediction["fold"] = groups[test], identity["fold"]
    job_dir = run_dir / "jobs" / identity["policy"] / identity["scheme"] / str(identity["seed"]) / identity["model"] / str(identity["fold"])
    previous = validate_cached_job(job_dir, fingerprint, identity, prediction)
    if previous is not None:
        return previous
    estimator, grid, feature_name = primary.make_model(identity["model"], identity["seed"], threads)
    x = features[feature_name][frame.universe_index.to_numpy(dtype=int)]
    search = GridSearchCV(estimator, grid, scoring="average_precision", cv=plan["inner"][identity["fold"]],
                          refit=True, n_jobs=1, error_score="raise", return_train_score=False)
    started = time.perf_counter()
    with warnings.catch_warnings(), threadpool_limits(limits=threads):
        warnings.simplefilter("error", ConvergenceWarning)
        search.fit(x[train], frame.label.to_numpy()[train])
        probability = search.predict_proba(x[test])[:, 1]
    prediction["probability"] = probability
    primary.write_csv(job_dir / "predictions.csv", prediction)
    record = {"fingerprint": fingerprint, **identity, "n_train": len(train), "n_test": len(test),
              "selected_params": search.best_params_, "inner_AP": float(search.best_score_),
              "candidate_params": search.cv_results_["params"],
              "candidate_mean_AP": search.cv_results_["mean_test_score"].tolist(),
              "seconds": time.perf_counter() - started,
              "metrics": primary.metrics(prediction.label.to_numpy(), probability),
              "predictions_sha256": primary.digest(job_dir / "predictions.csv")}
    primary.write_json(job_dir / "result.json", record)
    print(f"Done {identity} AP={record['metrics']['AP']:.4f} seconds={record['seconds']:.1f}", flush=True)
    return record


def summarize(run_dir: Path, records: list[dict], plans: list[dict], primary_dir: Path) -> None:
    all_predictions, fold_rows, seed_rows = [], [], []
    for record in records:
        names = ["policy", "scheme", "seed", "model", "fold"]
        path = run_dir / "jobs" / record["policy"] / record["scheme"] / str(record["seed"]) / record["model"] / str(record["fold"]) / "predictions.csv"
        if primary.digest(path) != record["predictions_sha256"]:
            raise ValueError(f"Prediction changed during summarization: {path}")
        frame = pd.read_csv(path)
        for name in ["policy", "scheme", "seed", "model"]:
            frame[name] = record[name]
        all_predictions.append(frame)
        fold_rows.append({**{key: record[key] for key in names}, "n_test": record["n_test"], **record["metrics"]})
    prediction_frame, fold_frame = pd.concat(all_predictions, ignore_index=True), pd.DataFrame(fold_rows)
    keys = ["policy", "scheme", "seed", "model"]
    for key, frame in prediction_frame.groupby(keys, sort=True):
        if len(frame) != 3538 or frame.sequence_id.duplicated().any() or frame.fold.nunique() != 5:
            raise ValueError(f"Incomplete out-of-fold series: {key}")
        result = dict(zip(keys, key)) | {"n": len(frame)} | primary.metrics(frame.label.to_numpy(), frame.probability.to_numpy())
        per_fold = [primary.metrics(part.label.to_numpy(), part.probability.to_numpy()) for _, part in frame.groupby("fold")]
        sizes = [len(part) for _, part in frame.groupby("fold")]
        for metric in ("AP", "AUROC"):
            result[f"{metric}_within_fold_macro"] = float(np.mean([row[metric] for row in per_fold]))
            result[f"{metric}_within_fold_weighted"] = float(np.average([row[metric] for row in per_fold], weights=sizes))
        seed_rows.append(result)
    seed_frame = pd.DataFrame(seed_rows)
    metrics = ["AP", "AUROC", "AP_within_fold_macro", "AUROC_within_fold_macro", "AP_within_fold_weighted", "AUROC_within_fold_weighted"]
    grouped = seed_frame.groupby(["policy", "scheme", "model"])
    aggregate = grouped[metrics].mean().add_suffix("_mean").join(grouped[metrics].std(ddof=1).add_suffix("_seed_sd")).join(grouped.size().rename("n_seeds")).reset_index()
    for name, frame in [("oof_predictions", prediction_frame), ("fold_metrics", fold_frame), ("seed_metrics", seed_frame), ("aggregate_metrics", aggregate)]:
        primary.write_csv(run_dir / f"{name}.csv", frame)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    primary_seed_path = primary_dir / "seed_metrics.csv"
    if primary.digest(primary_seed_path) != manifest["primary_seed_metrics_sha256"]:
        raise ValueError("Primary comparison changed since sensitivity fingerprinting")
    primary_seed = pd.read_csv(primary_seed_path)
    contrasts = []
    originals = {"pair_only": "random", "sequence70_pair": "sequence70", "sequence40_pair": "sequence40"}
    for row in seed_frame.itertuples():
        if row.scheme not in originals:
            continue
        reference = primary_seed.loc[(primary_seed.policy == row.policy) & (primary_seed.scheme == originals[row.scheme]) &
                                     (primary_seed.model == row.model) & (primary_seed.seed == row.seed)]
        if len(reference) != 1 or not bool(reference.iloc[0].complete) or int(reference.iloc[0].n) != row.n:
            raise ValueError("Missing complete primary comparison")
        source = reference.iloc[0]
        contrasts.append({"policy": row.policy, "scheme": row.scheme, "primary_scheme": originals[row.scheme],
                          "model": row.model, "seed": row.seed,
                          **{f"{metric}_{suffix}": float(value) for metric in ("AP", "AUROC") for suffix, value in
                             [("primary", source[metric]), ("paired", getattr(row, metric)), ("difference", getattr(row, metric) - source[metric])]}})
    primary.write_csv(run_dir / "pair_contrasts.csv", pd.DataFrame(contrasts))
    primary.write_json(run_dir / "completion.json", {"status": "complete", "completed_outer_fits": len(records),
        "requested_outer_fits": 330, "feasible_policy_scheme_seeds": sum(plan["feasible"] for plan in plans),
        "infeasible_policy_scheme_seeds": sum(not plan["feasible"] for plan in plans),
        "total_oof_rows": len(prediction_frame), "complete_seed_model_results": len(seed_frame),
        "output_sha256": {str(path.relative_to(run_dir)): primary.digest(path) for path in sorted(run_dir.rglob("*"))
                          if path.is_file() and path.name != "completion.json"}})


def execute(args: argparse.Namespace) -> str:
    source = args.root / "results" / "bib_revision"
    prepared_manifest, features, universe = primary.prepared_inputs(source)
    edges_path = source / "alignments" / "edges.tsv"
    alignment_hash = primary.validate_alignment_manifest(edges_path, source / "prepared" / "universe.fasta")
    edges = primary.load_edges(edges_path, set(universe.sequence_id))
    frames = {policy: primary.validate_frame(pd.read_csv(source / "prepared" / f"{policy}.csv"), policy, 3538)
              for policy in primary.POLICIES}
    primary.validate_policies(frames)
    pairs_path = args.root / "results" / "reproducibility" / "fully_matched_pairs.csv"
    pairs = pair_links(frames["fully_matched"], pd.read_csv(pairs_path))
    original_dir = source / "runs" / SETTINGS["primary_run"]
    original_manifest = json.loads((original_dir / "manifest.json").read_text(encoding="utf-8"))
    if original_manifest["prepared_manifest_sha256"] != primary.digest(source / "prepared" / "manifest.json"):
        raise ValueError("Sensitivity and original run must use identical prepared cohorts")
    if original_manifest["runner_sha256"] != primary.digest(Path(primary.__file__)):
        raise ValueError("Original runner source changed after the primary experiment")
    context = {"settings": SETTINGS, "models": MODELS, "seeds": SEEDS, "combinations": COMBINATIONS,
        "threads": args.threads, "post_hoc": True, "runtime": primary.versions(),
        "runner_sha256": primary.digest(Path(__file__)), "primary_runner_sha256": primary.digest(Path(primary.__file__)),
        "protocol_sha256": primary.digest(args.root / "docs" / "bib_revision" / "sensitivity_protocol.md"),
        "prepared_manifest_sha256": primary.digest(source / "prepared" / "manifest.json"),
        "edges_sha256": primary.digest(edges_path), "alignment_manifest_sha256": alignment_hash,
        "pair_table_sha256": primary.digest(pairs_path), "primary_manifest_sha256": primary.digest(original_dir / "manifest.json"),
        "primary_seed_metrics_sha256": primary.digest(original_dir / "seed_metrics.csv"),
        "feature_extractor_sha256": prepared_manifest["feature_extractor_sha256"]}
    fingerprint = primary.object_digest(context)
    run_dir = source / "sensitivity" / "runs" / fingerprint[:16]
    completed = validate_completed_run(run_dir, fingerprint)
    if not completed:
        primary.write_json(run_dir / "manifest.json", {"fingerprint": fingerprint, **context})
    print(f"Run directory: {run_dir}", flush=True)
    audit_rows, components, plans = [], [], []
    for policy, scheme, identity, paired in COMBINATIONS:
        frame = frames[policy]
        sequence_links = (primary.sequence_groups(frame.sequence_id.tolist(), edges, identity)[1]
                          if identity is not None else np.empty((0, 2), dtype=int))
        groups, links = union_groups(len(frame), sequence_links, pairs if paired else np.empty((0, 2), dtype=int))
        component = pd.DataFrame({"group": groups, "label": frame.label.to_numpy()}).groupby("group").label.agg(n="size", positive="sum").reset_index()
        component["negative"], component["policy"], component["scheme"] = component.n - component.positive, policy, scheme
        components.append(component)
        for seed in SEEDS:
            plan = nested_plan(frame, groups, links, seed)
            plan.update({"policy": policy, "scheme": scheme, "seed": seed, "groups": groups})
            plans.append(plan)
            stem = f"{policy}__{scheme}__{seed}"
            if not completed:
                primary.write_csv(run_dir / "splits" / f"{stem}__outer.csv", plan["outer_frame"])
                primary.write_csv(run_dir / "splits" / f"{stem}__inner.csv", plan["inner_frame"])
            audit_rows.append({"policy": policy, "scheme": scheme, "seed": seed, "feasible": plan["feasible"],
                "n_groups": len(component), "largest_group_n": int(component.n.max()),
                "largest_group_fraction": float(component.n.max() / len(frame)),
                "n_positive": int(frame.label.sum()), "n_negative": int((frame.label == 0).sum()),
                "sequence_alignment_rows": len(sequence_links), "pair_links": len(pairs) if paired else 0,
                "errors": plan["errors"], "outer_fold_audit": plan["outer_audit"], "inner_fold_audit": plan["inner_audit"]})
    if not completed:
        primary.write_json(run_dir / "preflight.json", audit_rows)
        primary.write_csv(run_dir / "components.csv", pd.concat(components, ignore_index=True))
    print(f"Preflight: {sum(plan['feasible'] for plan in plans)}/{len(plans)} feasible", flush=True)
    if args.command == "preflight":
        return fingerprint[:16]
    records = []
    for plan in plans:
        if not plan["feasible"]:
            continue
        for model in MODELS:
            for fold in range(SETTINGS["outer_folds"]):
                identity = {key: plan[key] for key in ("policy", "scheme", "seed")} | {"model": model, "fold": fold}
                records.append(evaluate_job(run_dir, fingerprint, frames[plan["policy"]], plan["groups"], features, plan, identity, args.threads))
    if completed:
        return fingerprint[:16]
    if records:
        summarize(run_dir, records, plans, original_dir)
    else:
        primary.write_json(run_dir / "completion.json", {"status": "complete_all_infeasible", "completed_outer_fits": 0,
            "requested_outer_fits": 330, "infeasible_policy_scheme_seeds": len(plans),
            "output_sha256": {str(path.relative_to(run_dir)): primary.digest(path) for path in sorted(run_dir.rglob("*"))
                              if path.is_file() and path.name != "completion.json"}})
    return fingerprint[:16]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["preflight", "run"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.threads <= 16:
        parser.error("Threads must be between 1 and 16")
    execute(args)


if __name__ == "__main__":
    main()
