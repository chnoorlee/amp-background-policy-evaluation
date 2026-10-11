"""Validate the added nested-CV evidence and render its manuscript tables."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

import bib_benchmark as primary
import bib_sensitivity as sensitivity


ROOT = Path(__file__).resolve().parents[1]
POLICY_LABELS = dict(zip(primary.POLICIES, ("Unmatched", "Length", "Charge/hydrophobicity", "Full")))
SCHEME_LABELS = {"sequence60": r"60\%", "sequence80": r"80\%", "pair_only": "Pairs only",
                 "sequence70_pair": r"70\% + pairs", "sequence40_pair": r"40\% + pairs"}
RANK_METRICS = ("AP", "AUROC", "AP_within_fold_macro", "AUROC_within_fold_macro",
                "AP_within_fold_weighted", "AUROC_within_fold_weighted")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def checked_run(root: Path, run_id: str) -> tuple[Path, dict]:
    if len(run_id) != 16 or any(char not in "0123456789abcdef" for char in run_id):
        raise ValueError("Invalid sensitivity run ID")
    run = root / "results/bib_revision/sensitivity/runs" / run_id
    manifest, completion = read_json(run / "manifest.json"), read_json(run / "completion.json")
    fingerprint = manifest.pop("fingerprint")
    if primary.object_digest(manifest) != fingerprint or fingerprint[:16] != run_id:
        raise ValueError("Sensitivity fingerprint mismatch")
    for relative, key in [("code/bib_sensitivity.py", "runner_sha256"),
                          ("code/bib_benchmark.py", "primary_runner_sha256"),
                          ("docs/bib_revision/sensitivity_protocol.md", "protocol_sha256"),
                          ("results/bib_revision/prepared/manifest.json", "prepared_manifest_sha256"),
                          ("results/bib_revision/alignments/edges.tsv", "edges_sha256"),
                          ("results/bib_revision/alignments/manifest.json", "alignment_manifest_sha256"),
                          ("results/reproducibility/fully_matched_pairs.csv", "pair_table_sha256"),
                          ("code/feature_extraction.py", "feature_extractor_sha256"),
                          (f"results/bib_revision/runs/{sensitivity.SETTINGS['primary_run']}/manifest.json",
                           "primary_manifest_sha256"),
                          (f"results/bib_revision/runs/{sensitivity.SETTINGS['primary_run']}/seed_metrics.csv",
                           "primary_seed_metrics_sha256")]:
        if primary.digest(root / relative) != manifest[key]:
            raise ValueError(f"Sensitivity source changed: {relative}")
    expected_counts = {"completed_outer_fits": 330, "requested_outer_fits": 330,
                       "feasible_policy_scheme_seeds": 33, "infeasible_policy_scheme_seeds": 0,
                       "complete_seed_model_results": 66, "total_oof_rows": 233508}
    if completion.get("status") != "complete" or any(completion.get(k) != v for k, v in expected_counts.items()):
        raise ValueError("Incomplete sensitivity experiment")
    actual = {p.relative_to(run).as_posix() for p in run.rglob("*") if p.is_file() and p.name != "completion.json"}
    declared = {Path(name).as_posix(): value for name, value in completion["output_sha256"].items()}
    if actual != set(declared):
        raise ValueError("Sensitivity completion inventory mismatch")
    for name, expected in declared.items():
        if primary.digest(run / name) != expected:
            raise ValueError(f"Sensitivity output changed: {name}")
    return run, completion


def verify_metrics(run: Path) -> pd.DataFrame:
    predictions = pd.read_csv(run / "oof_predictions.csv")
    saved = pd.read_csv(run / "seed_metrics.csv").set_index(["policy", "scheme", "seed", "model"])
    expected = {(p, s, seed, model) for p, s, _, _ in sensitivity.COMBINATIONS
                for seed, model in itertools.product(sensitivity.SEEDS, sensitivity.MODELS)}
    if set(saved.index) != expected or len(saved) != len(expected):
        raise ValueError("Sensitivity seed/model grid mismatch")
    rows = []
    for key, frame in predictions.groupby(["policy", "scheme", "seed", "model"]):
        if key not in expected or len(frame) != 3538 or frame.sequence_id.duplicated().any() or frame.fold.nunique() != 5:
            raise ValueError(f"Invalid sensitivity prediction cohort: {key}")
        if not np.isfinite(frame.probability).all() or not frame.probability.between(0, 1).all():
            raise ValueError("Invalid probability")
        record = primary.metrics(frame.label.to_numpy(), frame.probability.to_numpy())
        folds = [part for _, part in frame.groupby("fold")]
        scores = [primary.metrics(part.label.to_numpy(), part.probability.to_numpy()) for part in folds]
        for metric in ("AP", "AUROC"):
            record[f"{metric}_within_fold_macro"] = float(np.mean([s[metric] for s in scores]))
            record[f"{metric}_within_fold_weighted"] = float(np.average([s[metric] for s in scores], weights=[len(p) for p in folds]))
        for metric, value in record.items():
            if not np.isclose(value, saved.loc[key, metric], atol=1e-7, rtol=1e-7):
                raise ValueError(f"Sensitivity metric mismatch: {key}, {metric}")
        rows.append(dict(zip(["policy", "scheme", "seed", "model"], key)) | record)
    if len(rows) != len(expected):
        raise ValueError("Missing sensitivity prediction group")
    recomputed = pd.DataFrame(rows).groupby(["policy", "scheme", "model"])
    aggregate = recomputed[list(RANK_METRICS)].mean().add_suffix("_mean").join(
        recomputed[list(RANK_METRICS)].std(ddof=1).add_suffix("_seed_sd"))
    original = pd.read_csv(run / "aggregate_metrics.csv").set_index(["policy", "scheme", "model"])
    if set(original.index) != set(aggregate.index) or len(original) != len(aggregate):
        raise ValueError("Sensitivity aggregate grid mismatch")
    for key, row in aggregate.iterrows():
        if not np.allclose(row.to_numpy(), original.loc[key, row.index].to_numpy(dtype=float), atol=1e-7, rtol=1e-7):
            raise ValueError(f"Sensitivity aggregate mismatch: {key}")
    return aggregate


def render(root: Path, run_id: str) -> dict:
    run, completion = checked_run(root, run_id)
    aggregate = verify_metrics(run)
    audit = read_json(run / "preflight.json")
    destination = root / "paper/bib_revision/generated_sensitivity"
    destination.mkdir(parents=True, exist_ok=True)
    performance = [r"\begin{tabular}{llccc}", r"\toprule",
                   r"Background & Partition & Covariate AP & ESM-2 AP & ESM-2 macro AP \\", r"\midrule"]
    partitions = [r"\begin{tabular}{llrrrr}", r"\toprule",
                  r"Background & Partition & Groups & Largest (\%) & Fold size & Positive fraction \\", r"\midrule"]
    for policy, scheme, _, _ in sensitivity.COMBINATIONS:
        cov, esm = (aggregate.loc[(policy, scheme, model)] for model in sensitivity.MODELS)
        performance.append(f"{POLICY_LABELS[policy]} & {SCHEME_LABELS[scheme]} & " +
            f"${cov.AP_mean:.3f} \\pm {cov.AP_seed_sd:.3f}$ & ${esm.AP_mean:.3f} \\pm {esm.AP_seed_sd:.3f}$ & " +
            f"{esm.AP_within_fold_macro_mean:.3f}" + r" \\")
        records = [r for r in audit if r["policy"] == policy and r["scheme"] == scheme]
        folds = [f for record in records for f in record["outer_fold_audit"]]
        sizes, prevalence = [f["n_test"] for f in folds], [f["test_prevalence"] for f in folds]
        partitions.append(f"{POLICY_LABELS[policy]} & {SCHEME_LABELS[scheme]} & {records[0]['n_groups']} & " +
            f"{100 * records[0]['largest_group_fraction']:.1f} & {min(sizes)}--{max(sizes)} & " +
            f"{min(prevalence):.3f}--{max(prevalence):.3f}" + r" \\")
    for name, lines in [("performance", performance), ("partitions", partitions)]:
        lines.extend([r"\bottomrule", r"\end{tabular}"])
        (destination / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="ascii")
    numbers = []
    for prefix, scheme in [("PairOnly", "pair_only"), ("SeventyPair", "sequence70_pair"),
                           ("FortyPair", "sequence40_pair"), ("Sixty", "sequence60"), ("Eighty", "sequence80")]:
        for model, label in [("ESM_LR", "Esm"), ("covariates_LR", "Cov")]:
            row = aggregate.loc[("fully_matched", scheme, model)]
            for metric, suffix in [("AP_mean", "Ap"), ("AUROC_mean", "Auroc"),
                                   ("AP_within_fold_macro_mean", "MacroAp"), ("AP_within_fold_weighted_mean", "WeightedAp")]:
                numbers.append(r"\newcommand{\Sensitivity" + prefix + label + suffix + "}{" + f"{row[metric]:.3f}" + "}")
    (destination / "numbers.tex").write_text("\n".join(numbers) + "\n", encoding="ascii")
    trace = {"run_id": run_id, "completion_sha256": primary.digest(run / "completion.json"),
             "reporter_sha256": primary.digest(Path(__file__)), "verified_metrics_from_oof": True,
             "completed_outer_fits": completion["completed_outer_fits"],
             "generated_sha256": {p.name: primary.digest(p) for p in sorted(destination.glob("*.tex"))}}
    primary.write_json(root / "results/bib_revision/sensitivity/report/traceability.json", trace)
    return trace


def verify_report(root: Path) -> tuple[str, list[Path]]:
    trace_path = root / "results/bib_revision/sensitivity/report/traceability.json"
    trace = read_json(trace_path)
    run, _ = checked_run(root, trace["run_id"])
    if primary.digest(run / "completion.json") != trace["completion_sha256"] or primary.digest(Path(__file__)) != trace["reporter_sha256"]:
        raise ValueError("Sensitivity reporting source changed")
    for name, digest in trace["generated_sha256"].items():
        if Path(name).name != name or primary.digest(root / "paper/bib_revision/generated_sensitivity" / name) != digest:
            raise ValueError("Generated sensitivity manuscript file changed")
    return trace["run_id"], [trace_path] + [p for p in run.rglob("*") if p.is_file()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    print(json.dumps(render(args.root, args.run_id), indent=2))


if __name__ == "__main__":
    main()
