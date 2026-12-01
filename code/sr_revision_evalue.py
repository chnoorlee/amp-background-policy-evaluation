"""Reproduce the primary MMseqs graph, then vary its E-value filter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV
from threadpoolctl import threadpool_limits

import bib_alignments as alignments
import bib_benchmark as benchmark


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/bib_revision"
OUTPUT = SOURCE / "scientific_reports_revision_20261114/evalue"
THRESHOLDS = (1e6, 1e3, 1.0, 1e-3)
SEEDS = (42, 43, 44)
RAW_COLUMNS = ["query", "target", "nident", "alnlen", "qstart", "qend", "qlen",
               "tstart", "tend", "tlen", "reported_identity", "reported_qcov", "reported_tcov", "evalue"]


def tag(threshold: float) -> str:
    return f"{threshold:g}"


def search(output: Path, threads: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    archived = json.loads((SOURCE / "alignments/manifest.json").read_text())
    binary = ROOT / ".tools/linux/mmseqs2/usr/bin/mmseqs-avx2"
    fasta = SOURCE / "prepared/universe.fasta"
    if benchmark.digest(binary) != archived["binary_sha256"]:
        raise ValueError("MMseqs binary changed")
    if benchmark.digest(fasta) != archived["query_sha256"] or archived["query_sha256"] != archived["target_sha256"]:
        raise ValueError("Primary search input changed")
    raw = output / "raw_alignments_evalue.tsv"
    command = archived["command"].copy()
    start = command.index("easy-search")
    command[start + 1:start + 5] = [alignments.linux_path(fasta), alignments.linux_path(fasta),
        alignments.linux_path(raw), alignments.linux_path(output / "tmp")]
    command[command.index("--threads") + 1] = str(threads)
    command[command.index("--format-output") + 1] += ",evalue"
    context = {"input_sha256": benchmark.digest(fasta), "binary_sha256": benchmark.digest(binary),
               "archived_search_manifest_sha256": benchmark.digest(SOURCE / "alignments/manifest.json"),
               "command": command, "changes": ["output path", "thread count", "added E-value output column"]}
    receipt = output / "search_receipt.json"
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        if previous["context"] != context or previous["raw_sha256"] != benchmark.digest(raw):
            raise ValueError("E-value search cache or protocol changed")
        return
    before = time.perf_counter()
    with (output / "search.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    benchmark.write_json(receipt, {"status": "complete", "context": context,
        "seconds": time.perf_counter() - before, "raw_sha256": benchmark.digest(raw)})


def read_alignments(output: Path) -> pd.DataFrame:
    frame = pd.read_csv(output / "raw_alignments_evalue.tsv", sep="\t", names=RAW_COLUMNS)
    if frame.isna().any().any() or not np.isfinite(frame[RAW_COLUMNS[2:]].to_numpy()).all():
        raise ValueError("Alignment output contains missing or nonfinite fields")
    valid = ((frame.alnlen > 0) & (frame.nident > 0) & (frame.nident <= frame.alnlen)
             & (frame.qstart >= 1) & (frame.qend >= frame.qstart) & (frame.qend <= frame.qlen)
             & (frame.tstart >= 1) & (frame.tend >= frame.tstart) & (frame.tend <= frame.tlen))
    archived = json.loads((SOURCE / "alignments/manifest.json").read_text())
    if int((~valid).sum()) != archived["invalid_alignment_rows_excluded"]:
        raise ValueError("Invalid-coordinate exclusions changed in the repeated search")
    frame = frame.loc[valid].copy()
    frame["fident"] = frame.nident / frame.alnlen
    frame["qcov"] = (frame.qend - frame.qstart + 1) / frame.qlen
    frame["tcov"] = (frame.tend - frame.tstart + 1) / frame.tlen
    if frame.evalue.lt(0).any():
        raise ValueError("Negative E-value")
    frame = frame.loc[frame.fident.ge(.4) & frame.qcov.ge(.8) & frame.tcov.ge(.8)].copy()
    permissive = frame.loc[frame.evalue.le(1e6), benchmark.EDGE_COLUMNS].sort_values(benchmark.EDGE_COLUMNS).reset_index(drop=True)
    expected = benchmark.load_edges(SOURCE / "alignments/edges.tsv", set(pd.read_csv(SOURCE / "prepared/universe.csv").sequence_id))
    expected = expected.sort_values(benchmark.EDGE_COLUMNS).reset_index(drop=True)
    pd.testing.assert_frame_equal(permissive, expected, check_exact=False, rtol=1e-14, atol=1e-14)
    benchmark.write_json(output / "edge_reproduction.json", {
        "status": "passed", "n_rows": len(permissive), "all_permissive_edges_reproduced": True,
        "comparison": "sorted endpoints and all six edge fields; numeric tolerance 1e-14",
        "invalid_coordinate_rows": int((~valid).sum()),
        "archived_edges_sha256": benchmark.digest(SOURCE / "alignments/edges.tsv")})
    return frame


def graphs(output: Path, threads: int) -> None:
    search(output, threads)
    raw = read_alignments(output)
    universe = pd.read_csv(SOURCE / "prepared/universe.csv")
    frames = {p: pd.read_csv(SOURCE / f"prepared/{p}.csv") for p in benchmark.POLICIES}
    inventory, fold_rows, assignments = [], [], []
    for threshold in THRESHOLDS:
        edges = raw.loc[raw.evalue.le(threshold), benchmark.EDGE_COLUMNS].copy()
        edge_path = output / "graphs" / tag(threshold) / "edges.tsv"
        edge_path.parent.mkdir(parents=True, exist_ok=True)
        edges.to_csv(edge_path, sep="\t", index=False, header=False)
        for identity in (.4, .7):
            for policy, frame in {"universe": universe, **frames}.items():
                groups, links = benchmark.sequence_groups(frame.sequence_id.tolist(), edges, identity)
                counts = np.bincount(groups)
                unique_pairs = {tuple(sorted(pair)) for pair in links.tolist() if pair[0] != pair[1]}
                inventory.append({"evalue_threshold": threshold, "identity": identity, "policy": policy,
                    "n_sequences": len(frame), "n_components": len(counts), "n_singleton_components": int((counts == 1).sum()),
                    "largest_component": int(counts.max()), "largest_component_fraction": float(counts.max() / len(frame)),
                    "n_qualifying_alignment_rows": len(links), "n_undirected_nonself_pairs": len(unique_pairs)})
                assignments.append(frame[["sequence_id"]].assign(evalue_threshold=threshold, identity=identity, policy=policy, component=groups))
                if policy == "universe":
                    continue
                y = frame.label.to_numpy(dtype=int)
                for seed in SEEDS:
                    splits = benchmark.checked_splits(y, groups, 5, seed, True)
                    benchmark.validate_edge_boundaries(splits, links, len(frame))
                    split_frame = frame[["sequence_id", "label"]].assign(component=groups, fold=-1)
                    for fold, (train, test) in enumerate(splits):
                        split_frame.loc[test, "fold"] = fold
                        inner = benchmark.checked_splits(y[train], groups[train], 3, seed + 1000 + fold, True)
                        fold_rows.append({"evalue_threshold": threshold, "identity": identity, "policy": policy,
                            "seed": seed, "level": "outer", "outer_fold": fold, "fold": fold,
                            "n_train": len(train), "n_test": len(test), "n_positive": int(y[test].sum()),
                            "positive_prevalence": float(y[test].mean()), "n_test_components": len(set(groups[test]))})
                        for inner_fold, (inner_train, inner_test) in enumerate(inner):
                            indices = train[inner_test]
                            fold_rows.append({"evalue_threshold": threshold, "identity": identity, "policy": policy,
                                "seed": seed, "level": "inner", "outer_fold": fold, "fold": inner_fold,
                                "n_train": len(inner_train), "n_test": len(inner_test), "n_positive": int(y[indices].sum()),
                                "positive_prevalence": float(y[indices].mean()), "n_test_components": len(set(groups[indices]))})
                    benchmark.write_csv(output / "graphs" / tag(threshold) / f"{policy}__sequence{int(identity * 100)}__{seed}.csv", split_frame)
    inventory_frame = pd.DataFrame(inventory)
    fold_frame = pd.DataFrame(fold_rows)
    benchmark.write_csv(output / "component_inventory.csv", inventory_frame)
    benchmark.write_csv(output / "fold_prevalence.csv", fold_frame)
    benchmark.write_csv(output / "component_assignments.csv", pd.concat(assignments, ignore_index=True))
    summary = ["# E-value sensitivity", "", "The permissive search reproduced all archived primary edge rows.",
        "Only the retained E-value threshold changes; identity and bidirectional coverage remain fixed.",
        "All outer and inner grouped folds contain both classes and all qualifying edges stay inside outer folds.", "",
        "40% identity component counts (threshold: universe; unmatched; length; covariate; full):"]
    for threshold in THRESHOLDS:
        subset = inventory_frame.loc[inventory_frame.identity.eq(.4) & inventory_frame.evalue_threshold.eq(threshold)].set_index("policy")
        counts = "; ".join(str(int(subset.loc[p, "n_components"])) for p in ["universe", *benchmark.POLICIES])
        summary.append(f"- {threshold:g}: {counts}.")
    (output / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    inputs = {str(p.relative_to(ROOT)): benchmark.digest(p) for p in [Path(__file__), Path(benchmark.__file__),
        SOURCE / "prepared/universe.csv", SOURCE / "prepared/universe.fasta", SOURCE / "alignments/edges.tsv",
        SOURCE / "alignments/manifest.json", *[SOURCE / f"prepared/{p}.csv" for p in benchmark.POLICIES]]}
    graph_files = [output / name for name in ["component_inventory.csv", "fold_prevalence.csv",
        "component_assignments.csv", "raw_alignments_evalue.tsv", "search_receipt.json", "edge_reproduction.json"]]
    graph_files += list((output / "graphs").glob("*/*"))
    outputs = {str(p.relative_to(output)): benchmark.digest(p) for p in graph_files if p.is_file()}
    benchmark.write_json(output / "graph_manifest.json", {"status": "complete", "inputs_sha256": inputs,
        "outputs_sha256": outputs, "thresholds": THRESHOLDS, "identities": [.4, .7], "coverage": .8,
        "seeds": SEEDS, "runtime": benchmark.versions()})
    print("\n".join(summary), flush=True)


def fit(output: Path, thresholds: list[float], models: list[str], feature_directory: Path, threads: int) -> None:
    _, features, universe = benchmark.prepared_inputs(feature_directory)
    original = pd.read_csv(SOURCE / "prepared/universe.csv")
    pd.testing.assert_frame_equal(universe, original)
    if "ESM_LR" in models:
        receipt_path = feature_directory / "pinned_features/receipt.json"
        receipt = json.loads(receipt_path.read_text())
        if receipt["status"] != "complete" or receipt["n_inherited_historical"] != 0:
            raise ValueError("ESM sensitivity requires pinned vectors without historical feature reuse")
    raw = read_alignments(output)
    protocol = {"thresholds": thresholds, "models": models, "identity": .4, "coverage": .8,
        "seeds": SEEDS, "outer_folds": 5, "inner_folds": 3, "threads": threads,
        "features_manifest_sha256": benchmark.digest(feature_directory / "prepared/manifest.json"),
        "raw_sha256": benchmark.digest(output / "raw_alignments_evalue.tsv"),
        "benchmark_protocol": benchmark.PROTOCOL, "runner_sha256": benchmark.digest(Path(__file__)),
        "runtime": benchmark.versions()}
    fingerprint = benchmark.object_digest(protocol)
    destination = output / "fits" / fingerprint[:16]
    benchmark.write_json(destination / "protocol.json", protocol)
    records, predictions = [], []
    for threshold in thresholds:
        edges = raw.loc[raw.evalue.le(threshold), benchmark.EDGE_COLUMNS]
        for policy in benchmark.POLICIES:
            frame = pd.read_csv(SOURCE / f"prepared/{policy}.csv")
            indices = frame.universe_index.to_numpy(dtype=int)
            if frame.sequence.tolist() != universe.iloc[indices].sequence.tolist():
                raise ValueError("Feature-to-policy sequence alignment changed")
            y = frame.label.to_numpy(dtype=int)
            groups, links = benchmark.sequence_groups(frame.sequence_id.tolist(), edges, .4)
            for seed in SEEDS:
                outer = benchmark.checked_splits(y, groups, 5, seed, True)
                benchmark.validate_edge_boundaries(outer, links, len(frame))
                for model_name in models:
                    for fold, (train, test) in enumerate(outer):
                        directory = destination / tag(threshold) / policy / str(seed) / model_name / str(fold)
                        record_path, prediction_path = directory / "result.json", directory / "predictions.csv"
                        if record_path.exists():
                            record = json.loads(record_path.read_text())
                            if record["fingerprint"] != fingerprint or benchmark.digest(prediction_path) != record["predictions_sha256"]:
                                raise ValueError("Invalid cached sensitivity fit")
                            predicted = pd.read_csv(prediction_path)
                        else:
                            estimator, grid, feature_name = benchmark.make_model(model_name, seed, threads)
                            matrix = features[feature_name][indices]
                            inner = benchmark.checked_splits(y[train], groups[train], 3, seed + 1000 + fold, True)
                            searcher = GridSearchCV(estimator, grid, scoring="average_precision", cv=inner,
                                refit=True, n_jobs=1, error_score="raise", return_train_score=False)
                            start = time.perf_counter()
                            with warnings.catch_warnings(), threadpool_limits(limits=threads):
                                warnings.simplefilter("error", ConvergenceWarning)
                                searcher.fit(matrix[train], y[train])
                                probability = searcher.predict_proba(matrix[test])[:, 1]
                            predicted = frame.iloc[test][["sequence_id", "label"]].assign(probability=probability)
                            benchmark.write_csv(prediction_path, predicted)
                            record = {"fingerprint": fingerprint, "evalue_threshold": threshold, "policy": policy,
                                "seed": seed, "model": model_name, "fold": fold,
                                "selected_params": searcher.best_params_, "inner_AP": float(searcher.best_score_),
                                "candidate_params": searcher.cv_results_["params"],
                                "candidate_mean_AP": searcher.cv_results_["mean_test_score"].tolist(),
                                "seconds": time.perf_counter() - start,
                                "metrics": benchmark.metrics(y[test], probability),
                                "predictions_sha256": benchmark.digest(prediction_path)}
                            benchmark.write_json(record_path, record)
                            print(f"E={threshold:g} {policy} seed={seed} {model_name} fold={fold} AP={record['metrics']['AP']:.4f} seconds={record['seconds']:.1f}", flush=True)
                        records.append({k: record[k] for k in ["evalue_threshold", "policy", "seed", "model", "fold", "seconds"]} | record["metrics"])
                        predictions.append(predicted.assign(evalue_threshold=threshold, policy=policy, seed=seed, model=model_name, fold=fold))
    all_predictions = pd.concat(predictions, ignore_index=True)
    seed_records = []
    for keys, frame in all_predictions.groupby(["evalue_threshold", "policy", "seed", "model"], sort=True):
        if len(frame) != 3538 or frame.sequence_id.duplicated().any() or frame.fold.nunique() != 5:
            raise ValueError("Sensitivity OOF coverage is incomplete")
        seed_records.append(dict(zip(["evalue_threshold", "policy", "seed", "model"], keys))
                            | benchmark.metrics(frame.label.to_numpy(), frame.probability.to_numpy()))
    seed_frame = pd.DataFrame(seed_records)
    benchmark.write_csv(destination / "fold_metrics.csv", pd.DataFrame(records))
    benchmark.write_csv(destination / "oof_predictions.csv", all_predictions)
    benchmark.write_csv(destination / "seed_metrics.csv", seed_frame)
    summary = seed_frame.groupby(["evalue_threshold", "policy", "model"])[["AP", "AUROC", "Brier"]].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    benchmark.write_csv(destination / "summary.csv", summary.reset_index())
    benchmark.write_json(destination / "manifest.json", {"status": "complete", "fingerprint": fingerprint,
        "outer_fits": len(records), "no_hyperparameter_changes": True,
        "outputs_sha256": {str(p.relative_to(destination)): benchmark.digest(p) for p in destination.rglob("*") if p.is_file() and p.name != "manifest.json"}})
    print(f"Complete sensitivity fits: {destination}", flush=True)


def summarize(output: Path, covariate_run: Path, esm_run: Path, pinned_directory: Path) -> None:
    frames, inputs = [], {}
    graph_manifest_path = output / "graph_manifest.json"
    graph_manifest = json.loads(graph_manifest_path.read_text())
    if graph_manifest["status"] != "complete":
        raise ValueError("E-value graph reconstruction is incomplete")
    for name, expected in graph_manifest["outputs_sha256"].items():
        if benchmark.digest(output / name) != expected:
            raise ValueError(f"E-value graph output changed: {name}")
    for directory, expected_model, expected_thresholds in [
            (covariate_run, "covariates_LR", set(THRESHOLDS)),
            (esm_run, "ESM_LR", {1., 1e-3})]:
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest["status"] != "complete":
            raise ValueError("Sensitivity fit is incomplete")
        for name, expected in manifest["outputs_sha256"].items():
            if benchmark.digest(directory / name) != expected:
                raise ValueError("Sensitivity fit output changed")
        frame = pd.read_csv(directory / "seed_metrics.csv")
        if set(frame.model) != {expected_model} or set(frame.evalue_threshold) != expected_thresholds:
            raise ValueError("Unexpected model or threshold coverage")
        if len(frame) != len(expected_thresholds) * len(benchmark.POLICIES) * len(SEEDS):
            raise ValueError("Sensitivity seed coverage is incomplete")
        expected_keys = {(threshold, policy, seed) for threshold in expected_thresholds
                         for policy in benchmark.POLICIES for seed in SEEDS}
        actual_keys = set(zip(frame.evalue_threshold, frame.policy, frame.seed))
        if actual_keys != expected_keys or frame.duplicated(["evalue_threshold", "policy", "seed"]).any():
            raise ValueError("Sensitivity seed identities are incomplete or repeated")
        if manifest["outer_fits"] != len(expected_keys) * 5:
            raise ValueError("Sensitivity outer-fit count differs from the specified design")
        frames.append(frame)
        inputs[str((directory / "manifest.json").relative_to(ROOT))] = benchmark.digest(directory / "manifest.json")
    run_id_path = pinned_directory / "run_id.json"
    run_id = json.loads(run_id_path.read_text())["run_id"]
    baseline_path = pinned_directory / "runs" / run_id / "seed_metrics.csv"
    receipt_path = pinned_directory / "verification.json"
    receipt = json.loads(receipt_path.read_text())
    if (receipt["status"] != "complete" or receipt["run_id"] != run_id
            or receipt["n_outer_fits"] != 180 or receipt["n_seed_evaluations"] != 36
            or receipt["n_identical_outer_split_files"] != 36):
        raise ValueError("Pinned internal verification is incomplete")
    baseline_name = str(baseline_path.relative_to(pinned_directory)).replace("\\", "/")
    if baseline_name not in receipt["run_outputs_sha256"]:
        raise ValueError("Pinned verification does not bind the baseline seed metrics")
    for name, expected in (receipt["outputs_sha256"] | receipt["run_outputs_sha256"]).items():
        if benchmark.digest(pinned_directory / name) != expected:
            raise ValueError(f"Pinned internal output changed: {name}")
    baseline = pd.read_csv(baseline_path)
    expected_baseline = {(policy, scheme, seed) for policy in benchmark.POLICIES
                         for scheme in ("random", "sequence70", "sequence40") for seed in SEEDS}
    if (len(baseline) != 36 or set(baseline.model) != {"ESM_LR"}
            or set(zip(baseline.policy, baseline.scheme, baseline.seed)) != expected_baseline
            or baseline.duplicated(["policy", "scheme", "seed"]).any()):
        raise ValueError("Pinned baseline model or seed identities differ from the specified design")
    baseline = baseline.loc[baseline.scheme.eq("sequence40") & baseline.model.eq("ESM_LR")].copy()
    if len(baseline) != 12 or not baseline.complete.all() or baseline.smoke.any():
        raise ValueError("Pinned baseline sequence40 run is incomplete")
    baseline["evalue_threshold"] = 1e6
    frames.append(baseline[frames[1].columns])
    seeds = pd.concat(frames, ignore_index=True)
    keys = ["evalue_threshold", "model", "policy", "seed"]
    if seeds.duplicated(keys).any():
        raise ValueError("Repeated sensitivity seed result")
    summary = seeds.groupby(["evalue_threshold", "model", "policy"])[["AP", "AUROC", "Brier"]].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    contrasts = []
    for key, frame in seeds.groupby(["evalue_threshold", "model", "seed"], sort=True):
        frame = frame.set_index("policy")
        contrasts.append(dict(zip(["evalue_threshold", "model", "seed"], key))
            | {f"{metric}_fully_matched_minus_unmatched": float(frame.loc["fully_matched", metric]
                - frame.loc["original_unmatched", metric]) for metric in ["AP", "AUROC", "Brier"]})
    contrast_frame = pd.DataFrame(contrasts)
    baseline_covariate = pd.read_csv(SOURCE / "runs/3f8be24a7267496e/seed_metrics.csv")
    baseline_covariate = baseline_covariate.loc[baseline_covariate.scheme.eq("sequence40") & baseline_covariate.model.eq("covariates_LR")]
    reference = baseline_covariate.merge(seeds.loc[seeds.evalue_threshold.eq(1e6) & seeds.model.eq("covariates_LR")],
        on=["policy", "seed", "model"], validate="one_to_one", suffixes=("_archived", "_repeated"))
    if len(reference) != 12 or not np.array_equal(reference.AP_archived.to_numpy(), reference.AP_repeated.to_numpy()):
        raise ValueError("Permissive covariate baseline did not reproduce")
    benchmark.write_csv(output / "sensitivity_seed_metrics.csv", seeds)
    benchmark.write_csv(output / "sensitivity_summary.csv", summary.reset_index())
    benchmark.write_csv(output / "policy_contrasts.csv", contrast_frame)
    benchmark.write_csv(output / "covariate_baseline_reproduction.csv", reference)
    graph = pd.read_csv(output / "component_inventory.csv")
    text = ["# E-value sensitivity", "", "All 85,151 permissive archived edge rows were reproduced.",
        "E-value filtering uses the E-values reported by the repeated MMseqs search; identity and coverage are unchanged.",
        "All outer and inner folds passed class-presence checks; all qualifying edges remained inside outer folds.",
        "Covariate baseline seed APs reproduce the archived sequence40 results exactly.",
        "ESM baseline and both stricter-threshold reruns use the pinned regenerated vectors, with no historical vector reuse.",
        "Model selection retains the original three C values, five outer folds, three inner folds, and three seeds.", "",
        "40% identity component inventory:"]
    for threshold in THRESHOLDS:
        row = graph.loc[graph.identity.eq(.4) & graph.policy.eq("universe") & graph.evalue_threshold.eq(threshold)].iloc[0]
        text.append(f"- E <= {threshold:g}: {int(row.n_components)} components; largest {int(row.largest_component)} / {int(row.n_sequences)} sequences.")
    text += ["", "Mean out-of-fold AP (unmatched / fully matched):"]
    for (threshold, model), frame in seeds.groupby(["evalue_threshold", "model"], sort=True):
        means = frame.groupby("policy").AP.mean()
        delta = means["fully_matched"] - means["original_unmatched"]
        text.append(f"- E <= {threshold:g}, {model}: {means['original_unmatched']:.6f} / {means['fully_matched']:.6f}; difference {delta:+.6f}.")
    text += ["", "Changes in component size and fold prevalence mean that numerical results are sensitive to graph specification.",
        "A stricter significance filter can also miss weak short-peptide relationships; these thresholds do not establish a unique true homology graph."]
    (output / "summary.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    for path in [Path(__file__), output / "graph_manifest.json", baseline_path, run_id_path, receipt_path,
                 SOURCE / "runs/3f8be24a7267496e/seed_metrics.csv"]:
        inputs[str(path.relative_to(ROOT))] = benchmark.digest(path)
    final_outputs = ["sensitivity_seed_metrics.csv", "sensitivity_summary.csv", "policy_contrasts.csv",
                     "covariate_baseline_reproduction.csv", "summary.md"]
    benchmark.write_json(output / "manifest.json", {"status": "complete", "inputs_sha256": inputs,
        "outputs_sha256": {name: benchmark.digest(output / name) for name in final_outputs},
        "new_covariate_outer_fits": 240, "new_ESM_outer_fits": 120,
        "pinned_ESM_baseline_outer_fits_reused": 60, "runtime": benchmark.versions()})
    print("\n".join(text), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["graphs", "fit", "summarize"])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[1.0, 1e-3])
    parser.add_argument("--models", nargs="+", choices=["covariates_LR", "ESM_LR"], default=["covariates_LR"])
    parser.add_argument("--features", type=Path, default=SOURCE)
    parser.add_argument("--covariate-run", type=Path)
    parser.add_argument("--esm-run", type=Path)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.features = args.features.resolve()
    if args.covariate_run is not None:
        args.covariate_run = args.covariate_run.resolve()
    if args.esm_run is not None:
        args.esm_run = args.esm_run.resolve()
    if args.command == "graphs":
        graphs(args.output, args.threads)
    elif args.command == "fit":
        if any(threshold not in THRESHOLDS for threshold in args.thresholds):
            parser.error("Sensitivity threshold must be one of the graph thresholds")
        fit(args.output, args.thresholds, args.models, args.features, args.threads)
    elif args.covariate_run is None or args.esm_run is None:
        parser.error("summarize requires --covariate-run and --esm-run; --features selects the pinned baseline directory")
    else:
        summarize(args.output, args.covariate_run, args.esm_run, args.features)


if __name__ == "__main__":
    main()
