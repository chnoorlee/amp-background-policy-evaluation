"""Generate manuscript numbers and figures only from complete, validated runs."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from bib_benchmark import MODELS, POLICIES, ROOT, SCHEMES, digest, load_edges, write_csv, write_json
from bib_external_evaluation import EXTERNAL_PROTOCOL, bootstrap_policy_contrast, common_cohorts, endpoint_frames, endpoint_scores, source_frames, validate_evaluation_alignments


POLICY_LABELS = {
    "original_unmatched": "Unmatched", "length_only_matched": "Length",
    "covariate_only_matched": "Charge/hydrophobicity", "fully_matched": "Full",
}
POLICY_KEYS = dict(zip(POLICIES, ["Unmatched", "Length", "Covariate", "Full"]))
MODEL_LABELS = dict(zip(MODELS, ["3-variable LR", "35-descriptor LR", "460-descriptor RF", "460-descriptor LGBM", "ESM-2 LR"]))
MODEL_KEYS = dict(zip(MODELS, ["Cov", "Desc", "Forest", "Boost", "Esm"]))
SCHEME_LABELS = {"random": "Random", "sequence70": "70% groups", "sequence40": "40% groups"}
SCHEME_KEYS = {"random": "Random", "sequence70": "Seventy", "sequence40": "Forty"}
METRICS = ["AP", "AUROC", "F1", "MCC", "precision", "recall", "Brier"]
METRIC_KEYS = {metric: "Fone" if metric == "F1" else metric.capitalize() for metric in METRICS}
STRAINS = {"Escherichia coli ATCC 11775": "E. coli", "Staphylococcus aureus ATCC 12600": "S. aureus"}
COLORS = ["#246b89", "#bd6335", "#41834d", "#a0446e"]


def complete_internal(seeds: pd.DataFrame, folds: pd.DataFrame, context: dict) -> None:
    if context.get("smoke") or context.get("outer_folds") != 5 or context.get("inner_folds") != 3:
        raise ValueError("Manuscript requires the complete non-smoke nested design")
    columns = ["policy", "scheme", "model", "seed"]
    expected = set(itertools.product(POLICIES, SCHEMES, MODELS, [42, 43, 44]))
    if len(seeds) != len(expected) or set(map(tuple, seeds[columns].to_numpy())) != expected:
        raise ValueError("Missing or repeated policy/scheme/model/seed results")
    if not seeds.complete.all() or seeds.smoke.any() or not seeds.n.eq(3538).all():
        raise ValueError("Incomplete out-of-fold predictions")
    expected_folds = {(*key, fold) for key in expected for fold in range(5)}
    if len(folds) != len(expected_folds) or set(map(tuple, folds[columns + ["fold"]].to_numpy())) != expected_folds:
        raise ValueError("Missing or repeated outer-fold results")
    if not np.isfinite(seeds[METRICS].to_numpy()).all():
        raise ValueError("Nonfinite internal result")


def tex_value(value: float | None, digits: int = 3) -> str:
    return "NA" if pd.isna(value) else f"{value:.{digits}f}"


def tabular(path: Path, header: list[str], rows: list[list[str]], alignment: str) -> None:
    lines = [r"\begin{tabular}{" + alignment + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def internal_outputs(run: Path, generated: Path, report: Path) -> tuple[pd.DataFrame, dict]:
    generated.mkdir(parents=True, exist_ok=True)
    context = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    seeds = pd.read_csv(run / "seed_metrics.csv")
    folds = pd.read_csv(run / "fold_metrics.csv")
    complete_internal(seeds, folds, context)
    predicted = pd.read_csv(run / "oof_predictions.csv")
    keys = ["policy", "scheme", "model", "seed"]
    sensitivity = []
    for key, frame in predicted.groupby(keys, sort=True):
        if len(frame) != 3538 or frame.sequence_id.duplicated().any() or set(frame.fold) != set(range(5)):
            raise ValueError(f"Invalid sequence-level predictions: {key}")
        recorded = seeds.set_index(keys).loc[key]
        row = dict(zip(keys, key))
        for metric, scorer in [("AP", average_precision_score), ("AUROC", roc_auc_score)]:
            pooled = float(scorer(frame.label, frame.probability))
            if not np.isclose(pooled, recorded[metric], atol=1e-12, rtol=0):
                raise ValueError(f"Prediction/metric disagreement: {key} {metric}")
            within = [(len(fold), float(scorer(fold.label, fold.probability))) for _, fold in frame.groupby("fold")]
            row[metric + "_pooled"] = pooled
            row[metric + "_macro"] = float(np.mean([score for _, score in within]))
            row[metric + "_weighted"] = float(np.average([score for _, score in within], weights=[n for n, _ in within]))
        sensitivity.append(row)
    if len(sensitivity) != 180:
        raise ValueError("Missing prediction groups")
    sensitivity = pd.DataFrame(sensitivity)
    write_csv(report / "pooling_sensitivity.csv", sensitivity)
    aggregate = seeds.groupby(keys[:3])[METRICS].agg(["mean", "std"]).reset_index()
    aggregate.columns = [name if statistic == "" else f"{name}_{statistic}" for name, statistic in aggregate.columns]
    write_csv(report / "internal_metrics.csv", aggregate)
    numeric = {}
    for row in aggregate.to_dict("records"):
        prefix = POLICY_KEYS[row["policy"]] + SCHEME_KEYS[row["scheme"]] + MODEL_KEYS[row["model"]]
        for metric in METRICS:
            numeric[prefix + METRIC_KEYS[metric]] = row[metric + "_mean"]
    rows = []
    indexed = aggregate.set_index(keys[:3])
    for policy, model in itertools.product(POLICIES, MODELS):
        rows.append([POLICY_LABELS[policy], MODEL_LABELS[model]] + [tex_value(indexed.loc[(policy, scheme, model), "AP_mean"]) for scheme in SCHEMES])
    tabular(generated / "internal_ap.tex", ["Background", "Model", "Random", r"70\%", r"40\%"], rows, "llrrr")
    rows = []
    for policy, model in itertools.product(POLICIES, MODELS):
        rows.append([POLICY_LABELS[policy], MODEL_LABELS[model]] + [tex_value(indexed.loc[(policy, scheme, model), "AUROC_mean"]) for scheme in SCHEMES])
    tabular(generated / "internal_auroc.tex", ["Background", "Model", "Random", r"70\%", r"40\%"], rows, "llrrr")
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.5), sharey=True, layout="constrained")
    for axis, scheme in zip(axes, SCHEMES):
        matrix = np.array([[indexed.loc[(policy, scheme, model), "AP_mean"] for policy in POLICIES] for model in MODELS])
        artist = axis.imshow(matrix, vmin=0.4, vmax=1, cmap="cividis", aspect="auto")
        for i, j in np.ndindex(matrix.shape):
            axis.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center", fontsize=9, color="white" if matrix[i, j] < 0.73 else "black")
        axis.set_xticks(range(4), ["Unmatched", "Length", "Charge/\nhydrophobicity", "Full"], rotation=45, ha="right", fontsize=9)
        axis.set_yticks(range(5), [MODEL_LABELS[m] for m in MODELS], fontsize=9)
        axis.set_title(SCHEME_LABELS[scheme], fontsize=11)
    fig.colorbar(artist, ax=axes, label="Mean pooled out-of-fold AP", shrink=0.8)
    save_figure(fig, generated / "internal_ap")
    preflight = json.loads((run / "preflight.json").read_text(encoding="utf-8"))
    if len(preflight) != 36:
        raise ValueError("Missing partition preflight records")
    partitions = []
    for row in preflight:
        for fold, counts in enumerate(row["test_class_counts"]):
            partitions.append({"policy": row["policy"], "scheme": row["scheme"], "seed": row["seed"], "fold": fold,
                               "n_groups": row["n_groups"], "largest_group_fraction": row["largest_group_fraction"],
                               "test_positive": counts["1"], "test_negative": counts["0"],
                               "test_prevalence": counts["1"] / (counts["0"] + counts["1"])})
    write_csv(report / "partition_audit.csv", pd.DataFrame(partitions))
    rows = []
    for policy, scheme in itertools.product(POLICIES, SCHEMES[1:]):
        selected = [r for r in preflight if r["policy"] == policy and r["scheme"] == scheme]
        first = selected[0]
        prevalences = [c["1"] / (c["0"] + c["1"]) for r in selected for c in r["test_class_counts"]]
        rows.append([POLICY_LABELS[policy], SCHEME_LABELS[scheme].replace("%", r"\%"), str(first["n_groups"]),
                     f"{100 * first['largest_group_fraction']:.1f}" + r"\%", f"{min(prevalences):.3f}--{max(prevalences):.3f}"])
    tabular(generated / "partitions.tex", ["Background", "Partition", "Groups", "Largest", "Test prevalence"], rows, "llrrr")
    return aggregate, numeric


def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def verify_external(run: Path, internal_run: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    output = internal_run.parent.parent
    if run.parent.parent.parent.resolve() != output.resolve():
        raise ValueError("Internal and external runs do not share prepared training inputs")
    context = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    internal_context = json.loads((internal_run / "manifest.json").read_text(encoding="utf-8"))
    expected_training = digest(output / "prepared" / "manifest.json")
    if context["training_manifest_sha256"] != expected_training or internal_context["prepared_manifest_sha256"] != expected_training:
        raise ValueError("Runs do not match the current prepared training features")
    if context["external_manifest_sha256"] != digest(output / "external" / "manifest.json"):
        raise ValueError("External run does not match current prepared external features")
    prepared = json.loads((output / "external" / "manifest.json").read_text(encoding="utf-8"))
    assay, qmap, hashes = source_frames(ROOT)
    if prepared["source_sha256"] != hashes:
        raise ValueError("External source changed after the evaluated preparation")
    if context["protocol"] != EXTERNAL_PROTOCOL:
        raise ValueError("External protocol changed after evaluation")
    for name, expected in validate_evaluation_alignments(output).items():
        if context[name] != expected:
            raise ValueError("Alignment provenance changed after external evaluation")
    values = pd.read_csv(run / "endpoint_metrics.csv")
    pairs = pd.read_csv(run / "paired_bootstrap.csv")
    probabilities = pd.read_csv(run / "probabilities.csv")
    cohort = pd.read_csv(run / "cohort_membership.csv")
    training_universe = pd.read_csv(output / "prepared" / "universe.csv")
    external_universe = pd.read_csv(output / "external" / "universe.csv")
    edges = load_edges(output / "external" / "alignments" / "edges.tsv", set(training_universe.sequence_id).union(external_universe.sequence_id))
    pd.testing.assert_frame_equal(cohort, common_cohorts(external_universe, training_universe, edges))
    if probabilities.duplicated(["sequence", "policy", "model"]).any() or cohort.sequence.duplicated().any():
        raise ValueError("Repeated external predictions or cohort sequences")
    for (policy, model), frame in probabilities.groupby(["policy", "model"]):
        record = json.loads((run / "models" / policy / model / "result.json").read_text(encoding="utf-8"))
        path = run / "models" / policy / model / "probabilities.csv"
        if record["fingerprint"] != context["fingerprint"] or digest(path) != record["probabilities_sha256"]:
            raise ValueError("External model prediction provenance mismatch")
        original = pd.read_csv(path).set_index("sequence").probability.sort_index()
        combined = frame.set_index("sequence").probability.sort_index()
        pd.testing.assert_series_equal(original, combined)
    key_columns = ["dataset", "endpoint", "threshold", "filter", "model", "policy"]
    if values.duplicated(key_columns).any():
        raise ValueError("Duplicate external endpoint keys")
    indexed = values.set_index(key_columns)
    pair_keys = ["dataset", "endpoint", "threshold", "filter", "model", "metric"]
    if pairs.duplicated(pair_keys).any():
        raise ValueError("Duplicate external contrast keys")
    indexed_pairs = pairs.set_index(pair_keys)
    expected_keys, expected_pairs = set(), set()
    for endpoint, source in endpoint_frames(assay, qmap):
        source = source.merge(cohort, on="sequence", validate="many_to_one")
        for filter_name, model in itertools.product(EXTERNAL_PROTOCOL["filters"], MODELS):
            selected = source.loc[source[filter_name]]
            scored = selected.merge(probabilities.loc[probabilities.model.eq(model), ["sequence", "probability", "policy"]], on="sequence", validate="one_to_many")
            for policy in POLICIES:
                key = (endpoint["dataset"], endpoint["endpoint"], endpoint["threshold"], filter_name, model, policy)
                expected_keys.add(key)
                recomputed = endpoint_scores(scored.loc[scored.policy.eq(policy)])
                recorded = indexed.loc[key]
                for name in ["n", "n_positive", "n_negative", *METRICS, "P_at_10", "P_at_20"]:
                    expected, observed = recomputed[name], recorded[name]
                    if not (pd.isna(expected) and pd.isna(observed)) and not np.isclose(expected, observed, atol=1e-12, rtol=0):
                        raise ValueError(f"External prediction/metric disagreement: {key} {name}")
            if endpoint["primary"]:
                paired = scored.pivot(index="sequence", columns="policy", values="probability").reset_index()
                paired = paired.merge(selected[["sequence", "label"]], on="sequence", validate="one_to_one")
                for calculated in bootstrap_policy_contrast(paired):
                    key = (endpoint["dataset"], endpoint["endpoint"], endpoint["threshold"], filter_name, model, calculated["metric"])
                    expected_pairs.add(key)
                    recorded = indexed_pairs.loc[key]
                    for name in ["point_difference", "lower_95", "upper_95", "valid_replicates"]:
                        expected, observed = calculated[name], recorded[name]
                        if not (pd.isna(expected) and pd.isna(observed)) and not np.isclose(expected, observed, atol=1e-12, rtol=0):
                            raise ValueError(f"External bootstrap disagreement: {key} {name}")
    if set(indexed.index) != expected_keys or set(indexed_pairs.index) != expected_pairs:
        raise ValueError("Incomplete external endpoint or contrast grid")
    return values, pairs


def external_outputs(run: Path, internal_run: Path, generated: Path, report: Path) -> dict:
    completion = json.loads((run / "completion.json").read_text(encoding="utf-8"))
    if completion["models_completed"] != 20 or completion["bootstrap_replicates"] != 2000 or completion["protocol_deviations"]:
        raise ValueError("External analysis is incomplete or deviates from the specified design")
    values, pairs = verify_external(run, internal_run)
    if len(values) != 1400 or len(pairs) != 40:
        raise ValueError("Incomplete external endpoint or contrast grid")
    numeric = {}
    primary = values.loc[values.primary & values["filter"].eq("exact_disjoint")]
    rows = []
    for endpoint, model, policy in itertools.product(STRAINS, MODELS, ["original_unmatched", "fully_matched"]):
        row = primary.loc[primary.endpoint.eq(endpoint) & primary.model.eq(model) & primary.policy.eq(policy)]
        if len(row) != 1:
            raise ValueError("Repeated or missing primary result")
        row = row.iloc[0]
        prefix = ("Ecoli" if endpoint.startswith("Escherichia") else "Saureus") + POLICY_KEYS[policy] + MODEL_KEYS[model]
        for metric in METRICS:
            numeric[prefix + METRIC_KEYS[metric]] = None if pd.isna(row[metric]) else float(row[metric])
        rows.append([STRAINS[endpoint], MODEL_LABELS[model], POLICY_LABELS[policy], f"{int(row.n_positive)}/{int(row.n)}", tex_value(row.AP), tex_value(row.AUROC)])
    tabular(generated / "primary_external.tex", ["Strain", "Model", "Background", "Active/$n$", "AP", "AUROC"], rows, "lllrrr")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharex=True, sharey=True, layout="constrained")
    for column, endpoint in enumerate(STRAINS):
        axis = axes[column]
        subset = pairs.loc[pairs.endpoint.eq(endpoint) & pairs["filter"].eq("exact_disjoint") & pairs.metric.eq("AP")].set_index("model").loc[list(MODELS)]
        for j, row in enumerate(subset.itertuples()):
            if pd.notna(row.point_difference):
                axis.hlines(j, row.lower_95, row.upper_95, color=COLORS[column], linewidth=2)
                axis.plot(row.point_difference, j, "o", color=COLORS[column], markersize=5)
        axis.axvline(0, color="#777777", linewidth=0.8, linestyle="--")
        axis.set_yticks(range(5), [MODEL_LABELS[m] for m in MODELS], fontsize=9)
        if column == 0:
            axis.invert_yaxis()
        axis.set_title(STRAINS[endpoint] + ", exact-disjoint", fontsize=11)
        axis.set_xlabel("AP difference: full matching minus unmatched")
        axis.grid(axis="x", alpha=0.2)
    save_figure(fig, generated / "external_contrasts")
    rows = []
    for row in pairs.loc[pairs["filter"].eq("exact_disjoint") & pairs.metric.eq("AP")].itertuples():
        rows.append([STRAINS[row.endpoint], MODEL_LABELS[row.model], tex_value(row.point_difference), f"[{tex_value(row.lower_95, 4)}, {tex_value(row.upper_95, 4)}]"])
    tabular(generated / "external_ap_contrasts.tex", ["Strain", "Model", r"$\Delta$AP", r"95\% interval"], rows, "llrr")
    qmap = values.loc[values.dataset.eq("QMAP")]
    rows = []
    for row in qmap.loc[qmap.model.eq("ESM_LR")].itertuples():
        species = "E. coli" if str(row.endpoint).startswith("Escherichia") else "S. aureus"
        filt = "Exact" if row.filter == "exact_disjoint" else r"70\%"
        rows.append([species, filt, POLICY_LABELS[row.policy], f"{int(row.n_positive)}/{int(row.n)}", tex_value(row.AP), tex_value(row.AUROC)])
    tabular(generated / "qmap_esm.tex", ["Species", "Filter", "Background", "Active/$n$", "AP", "AUROC"], rows, "lllrrr")
    write_csv(report / "primary_external.csv", primary)
    write_csv(report / "external_paired_contrasts.csv", pairs)
    return numeric


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--internal-run", required=True, type=Path)
    parser.add_argument("--external-run", required=True, type=Path)
    parser.add_argument("--paper", type=Path, default=ROOT / "paper" / "bib_revision")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "bib_revision" / "report")
    args = parser.parse_args()
    generated = args.paper / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    aggregate, numbers = internal_outputs(args.internal_run, generated, args.output)
    numbers.update(external_outputs(args.external_run, args.internal_run, generated, args.output))
    if any(not key.isascii() or not key.isalpha() for key in numbers):
        raise ValueError("LaTeX command names must contain only ASCII letters")
    (generated / "numbers.tex").write_text("% Generated from validated completed runs; do not edit numbers by hand.\n" + "\n".join(
        f"\\newcommand{{\\{key}}}{{{tex_value(value)}}}" for key, value in sorted(numbers.items())
    ) + "\n", encoding="ascii")
    sources = [args.internal_run / name for name in ["manifest.json", "seed_metrics.csv", "fold_metrics.csv", "oof_predictions.csv", "preflight.json"]]
    sources += [args.external_run / name for name in ["manifest.json", "completion.json", "endpoint_metrics.csv", "paired_bootstrap.csv", "probabilities.csv"]]
    write_json(args.output / "traceability.json", {
        "reporting_source_sha256": digest(Path(__file__)), "source_files": {str(p): digest(p) for p in sources},
        "internal_run": str(args.internal_run), "external_run": str(args.external_run),
        "numeric_macros": numbers, "generated_sha256": {p.name: digest(p) for p in sorted(generated.iterdir()) if p.is_file()},
        "validation": {"internal_outer_jobs": 900, "internal_seed_results": 180, "external_models": 20, "external_endpoint_results": 1400},
    })
    print(aggregate[["policy", "scheme", "model", "AP_mean", "AUROC_mean"]].to_string(index=False))
    print(f"Validated manuscript inputs: {generated}")


if __name__ == "__main__":
    main()
