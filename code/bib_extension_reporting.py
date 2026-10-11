"""Traceable tables and figures for the September 14 assay extension."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import bib_assay_transfer as assay
import bib_background_assay_transfer as repeated
from bib_benchmark import digest, write_csv, write_json


ROOT = assay.ROOT
OUTPUT = Path("results/bib_revision/extension_report_20260914")
GENERATED = Path("paper/bib_revision/generated_extension")
KEYS = repeated.ENDPOINT_KEYS + ["threshold_uM", "filter"]
STUDIES = {"AmpDiffusion2025": "AMP-Diffusion", "apex_2024": "APEX",
           "hydramp_2023": "HydrAMP", "deepamp_2024": "deepAMP"}


def primary_mask(frame: pd.DataFrame) -> pd.Series:
    return (frame.model.eq("ESM_LR") & frame.threshold_uM.eq(32)
            & frame.species.isin(assay.PRIMARY_SPECIES))


def verify_primary_points(metrics: pd.DataFrame, memberships: pd.DataFrame,
                          predictions: pd.DataFrame, is_repeated: bool) -> dict:
    """Recompute primary point estimates with sklearn, independently of endpoint_tables."""
    metrics = metrics.loc[primary_mask(metrics)]
    config = (["replicate_seed"] if is_repeated else []) + ["policy", "model"]
    if metrics.empty or metrics.duplicated(KEYS + config).any():
        raise ValueError("Empty or duplicated primary metric inventory")
    models = {key: part for key, part in predictions.groupby(config)}
    counts = {"endpoint_cohorts": 0, "model_endpoint_scores": 0, "undefined_scores": 0}
    grouped_membership = {key: part for key, part in memberships.groupby(KEYS)}
    for key, scores in metrics.groupby(KEYS):
        if key not in grouped_membership:
            raise ValueError("Primary endpoint membership is missing")
        member = grouped_membership[key]
        selected = member.loc[member.included.eq(True)]
        if selected.sequence_id.duplicated().any() or not selected.label.isin([0, 1]).all():
            raise ValueError("Primary endpoint has duplicated sequences or invalid labels")
        labels = selected.label.to_numpy(dtype=int)
        n, n_positive = len(labels), int(labels.sum())
        if len(scores) != (40 if is_repeated else 4):
            raise ValueError("Primary endpoint lacks its complete fitted-policy inventory")
        for record in scores.to_dict("records"):
            model_key = tuple(record[name] for name in config)
            if model_key not in models:
                raise ValueError("Primary prediction configuration is missing")
            model = models[model_key]
            if model.sequence_id.duplicated().any():
                raise ValueError("Duplicated primary predictions")
            joined = selected[["sequence_id", "sequence"]].merge(
                model[["sequence_id", "sequence", "probability"]],
                on=["sequence_id", "sequence"], how="left", validate="one_to_one")
            probability = joined.probability.to_numpy(dtype=float)
            if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
                raise ValueError("Missing or invalid primary probabilities")
            expected_counts = {"n": n, "n_positive": n_positive, "n_negative": n - n_positive,
                               "n_sequence_components": int(selected.component70.nunique())}
            for field, value in expected_counts.items():
                if record[field] != value:
                    raise ValueError(f"Primary count mismatch: {field}")
            both = 0 < n_positive < n
            expected = {"AP": average_precision_score(labels, probability) if both else np.nan,
                        "AUROC": roc_auc_score(labels, probability) if both else np.nan}
            for name, value in expected.items():
                if not np.isclose(record[name], value, rtol=1e-11, atol=1e-12, equal_nan=True):
                    raise ValueError(f"Primary point estimate mismatch: {name}")
            counts["model_endpoint_scores"] += 1
            counts["undefined_scores"] += int(not both)
        counts["endpoint_cohorts"] += 1
    return counts


def verify_construction_means(metrics: pd.DataFrame, summaries: pd.DataFrame) -> int:
    scores = metrics.loc[primary_mask(metrics)]
    summaries = summaries.loc[primary_mask(summaries)]
    checked = 0
    for metric in ("AP", "AUROC"):
        pivot = scores.pivot(index=KEYS + ["replicate_seed"], columns="policy", values=metric)
        differences = pivot.fully_matched - pivot.original_unmatched
        for key, values in differences.groupby(level=KEYS):
            selected = summaries.loc[summaries.metric.eq(metric)]
            for field, value in zip(KEYS, key):
                selected = selected.loc[selected[field].eq(value)]
            if len(selected) != 1 or len(values) != 10:
                raise ValueError("Incomplete paired construction summary")
            row = selected.iloc[0]
            finite = values.notna()
            expected = {"mean": values.mean() if finite.all() else np.nan,
                        "minimum": values.min() if finite.all() else np.nan,
                        "maximum": values.max() if finite.all() else np.nan,
                        "n_defined_pairs": int(finite.sum()),
                        "n_positive_contrasts": int((values > 0).sum()),
                        "n_negative_contrasts": int((values < 0).sum())}
            for field, value in expected.items():
                if not np.isclose(row[field], value, rtol=1e-11, atol=1e-12, equal_nan=True):
                    raise ValueError(f"Construction summary mismatch: {field}")
            checked += 1
    return checked


def latex(value) -> str:
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
                    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}"}
    return "".join(replacements.get(character, character) for character in str(value))


def number(value, signed: bool = False) -> str:
    return "NA" if pd.isna(value) else format(value, "+.3f" if signed else ".3f")


def endpoint_label(row) -> str:
    species = "E. coli" if row.species == "Escherichia coli" else "S. aureus"
    strain = row.strain.replace(row.species, "").strip()
    batch = {"Figure2A": "", "apex_selected": "selected", "scoring_function_selected": "score-selected",
             "round1_initial_validation": "round 1", "round2_targeted_preselection": "round 2",
             "reference_round_unspecified": "reference", "round1_T1": "T1", "round2_T2": "T2"}.get(row.assay_id, row.assay_id)
    return f"{STUDIES.get(row.study_id, row.study_id)} {batch} / {species} {strain}".replace("  /", " /")


def generate_tables(generated: Path, admission: pd.DataFrame, summaries: pd.DataFrame,
                    overlap: pd.DataFrame) -> None:
    lines = [r"\begin{table}[htbp]", r"\centering\small",
             r"\caption{Admission of published assay observations. Counts refer to peptide--strain cells, not independent experiments. Direct-neighbor filtering uses the common union of all 120 repeated-background models.}",
             r"\label{tab:extension-admission}", r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Source & Reported cells & Eligible cells & Eligible peptides & 70\% retained cells \\", r"\midrule"]
    for row in admission.itertuples():
        lines.append(f"{latex(STUDIES.get(row.study_id, row.study_id))} & {row.n_reported} & {row.n_eligible} & {row.n_eligible_sequences} & {row.n_sequence70_cells} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (generated / "admission.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    primary = summaries.loc[primary_mask(summaries) & summaries.metric.eq("AP")
                            & summaries["filter"].eq("sequence70_disjoint")]
    lines = [r"\begingroup\scriptsize\setlength{\tabcolsep}{3pt}",
             r"\begin{longtable}{p{0.33\textwidth}rrrrp{0.20\textwidth}}",
             r"\caption{Protocol-fixed primary assay endpoints in the repeated-background extension. $\Delta$AP is fully matched minus unmatched, averaged over ten fixed fitted pairs. Intervals resample external sequence components; they do not estimate uncertainty across future background constructions. NA endpoints remain listed.}\label{tab:extension-primary}\\",
             r"\toprule Endpoint & $n_+/n_-$ & Components & Mean $\Delta$AP & Negative pairs & 95\% component interval \\",
             r"\midrule\endfirsthead", r"\toprule Endpoint & $n_+/n_-$ & Components & Mean $\Delta$AP & Negative pairs & 95\% component interval \\",
             r"\midrule\endhead"]
    for row in primary.itertuples():
        interval = (f"[{number(row.lower95, True)}, {number(row.upper95, True)}]" if pd.notna(row.lower95)
                    else latex(str(row.interval_reason).replace("_", " ")))
        lines.append(f"{latex(endpoint_label(row))} & {row.n_positive}/{row.n_negative} & {row.n_components} & {number(row.mean, True)} & {row.n_negative_contrasts}/{row.n_defined_pairs} & {interval} " + r"\\")
    lines += [r"\bottomrule", r"\end{longtable}", r"\endgroup"]
    (generated / "primary_endpoints.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lines = [r"\begin{table}[htbp]\centering\small", r"\caption{Background reuse across ten constructions. Overlap is the number of shared background sequences divided by 1,769, averaged over all 45 construction pairs within a policy.}",
             r"\label{tab:background-reuse}\begin{tabular}{lrr}\toprule", r"Policy & Distinct background sequences & Mean overlap (\%)\\\midrule"]
    for row in overlap.itertuples():
        lines.append(f"{latex(row.policy.replace('_', ' '))} & {row.unique_backgrounds_across_replicates} & {100 * row.mean_overlap_fraction:.1f} " + r"\\")
    lines += [r"\bottomrule\end{tabular}\end{table}"]
    (generated / "background_reuse.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_figure(generated: Path, summaries: pd.DataFrame) -> None:
    selected = summaries.loc[primary_mask(summaries) & summaries.metric.eq("AP")
                              & summaries["filter"].eq("sequence70_disjoint") & summaries.n.gt(0)]
    if selected.empty:
        raise ValueError("No admitted primary endpoints to display")
    with plt.rc_context({"font.size": 9, "font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        figure, axis = plt.subplots(figsize=(8, max(3.4, len(selected) * 0.43)))
        ticks, labels = [], []
        for y, row in enumerate(selected.itertuples()):
            ticks.append(y)
            labels.append(f"{endpoint_label(row)}  [{row.n_positive}/{row.n_negative}; k={row.n_components}]")
            if pd.isna(row.mean):
                axis.text(0.015, y, "NA: one observed class", va="center", fontsize=8)
                continue
            axis.plot([row.minimum, row.maximum], [y, y], color="#626262", lw=1.5,
                      label="Range across 10 constructions")
            if pd.notna(row.lower95):
                axis.plot([row.lower95, row.upper95], [y, y], color="#007B83", lw=5, alpha=0.5,
                          label="95% external-component interval")
            axis.plot(row.mean, y, "o", color="#8D2453", markersize=4,
                      label="Mean paired difference")
        axis.axvline(0, color="#202020", lw=0.8, ls="--")
        axis.set_yticks(ticks, labels)
        axis.invert_yaxis()
        axis.set_xlabel("AP difference: fully matched minus unmatched")
        axis.spines[["top", "right"]].set_visible(False)
        legend_handles = {}
        for handle, label in zip(*axis.get_legend_handles_labels()):
            legend_handles.setdefault(label, handle)
        if legend_handles:
            axis.legend(legend_handles.values(), legend_handles.keys(), loc="lower center",
                        bbox_to_anchor=(0.12, 1.02), frameon=False, fontsize=8)
        figure.tight_layout()
        figure.savefig(generated / "construction_transfer.pdf", bbox_inches="tight")
        figure.savefig(generated / "construction_transfer.png", dpi=180, bbox_inches="tight")
        plt.close(figure)


def capture_sources(root: Path) -> dict[str, str]:
    """Capture report inputs before reading data, and bind data to study seals."""
    source_paths = [root / "code/bib_extension_reporting.py"]
    seal_paths = []
    for directory, contrast in ((root / assay.OUTPUT, "paired_component_contrasts"),
                                (root / repeated.OUTPUT, "construction_summary")):
        source_paths.extend(directory / "analysis" / f"{stem}.csv"
                            for stem in ("endpoint_metrics", "endpoint_membership", contrast))
        source_paths.append(directory / "predictions/probabilities.csv")
        seal_paths.extend([directory / "provenance.json", *(directory / f"{stage}.json" for stage in assay.STAGES)])
    source_paths.extend([root / assay.OUTPUT / "prepared/measurements.csv",
                         root / repeated.OUTPUT / "alignments/cohorts.csv",
                         root / repeated.BACKGROUND / "inventory/overlap_summary.csv", *seal_paths])
    captured = {path.relative_to(root).as_posix(): digest(path) for path in source_paths}
    bound = {}
    for path in seal_paths:
        record = assay.read_json(path)
        base = root if path.name == "provenance.json" else path.parent
        for relative, expected in record["files"].items():
            name = assay.checked_path(base, relative).relative_to(root).as_posix()
            if name in bound and bound[name] != expected:
                raise ValueError(f"Conflicting study source seals: {name}")
            bound[name] = expected
    data_paths = set(captured) - {path.relative_to(root).as_posix() for path in seal_paths}
    data_paths.remove("code/bib_extension_reporting.py")
    for name in data_paths:
        if name not in bound or captured[name] != bound[name]:
            raise ValueError(f"Report source is missing from or differs from its study seal: {name}")
    assay.verify_hashes(root, captured)
    return captured


def build(root: Path) -> dict:
    original_dir, repeated_dir = root / assay.OUTPUT, root / repeated.OUTPUT
    source_hashes = capture_sources(root)
    verification = {"original": assay.verify(root, original_dir), "repeated": repeated.verify(root, repeated_dir)}
    output, generated = root / OUTPUT, root / GENERATED
    if output.exists() and any(output.iterdir()) or generated.exists() and any(generated.iterdir()):
        raise ValueError("Report output already exists; preserve it before regeneration")
    tables = {}
    for name, directory in (("original", original_dir), ("repeated", repeated_dir)):
        loaded = {stem: pd.read_csv(directory / "analysis" / f"{stem}.csv")
                  for stem in ("endpoint_metrics", "endpoint_membership")}
        predictions = pd.read_csv(directory / "predictions/probabilities.csv")
        verification[name + "_independent_points"] = verify_primary_points(
            loaded["endpoint_metrics"], loaded["endpoint_membership"], predictions, name == "repeated")
        contrast_name = "construction_summary" if name == "repeated" else "paired_component_contrasts"
        contrast = pd.read_csv(directory / "analysis" / f"{contrast_name}.csv")
        if name == "repeated":
            verification["independent_construction_summaries"] = verify_construction_means(loaded["endpoint_metrics"], contrast)
        tables[name] = {**loaded, "contrasts": contrast}
    measurements_path = original_dir / "prepared/measurements.csv"
    cohort_path = repeated_dir / "alignments/cohorts.csv"
    measurements = pd.read_csv(measurements_path, keep_default_na=False)
    cohorts = pd.read_csv(cohort_path)
    admitted = measurements.loc[measurements.eligible.eq(True)].merge(cohorts, on="sequence", validate="many_to_one")
    admission = []
    for study, part in measurements.groupby("study_id"):
        eligible = admitted.loc[admitted.study_id.eq(study)]
        admission.append({"study_id": study, "n_reported": len(part), "n_eligible": len(eligible),
                          "n_eligible_sequences": int(eligible.sequence.nunique()),
                          "n_sequence70_cells": int(eligible.sequence70_disjoint.sum()),
                          "n_sequence70_sequences": int(eligible.loc[eligible.sequence70_disjoint].sequence.nunique())})
    admission = pd.DataFrame(admission)
    overlap_path = root / repeated.BACKGROUND / "inventory/overlap_summary.csv"
    overlap = pd.read_csv(overlap_path)
    assay.verify_hashes(root, source_hashes)
    output.mkdir(parents=True, exist_ok=True)
    generated.mkdir(parents=True, exist_ok=True)
    write_csv(output / "source_admission.csv", admission)
    for name, table in tables.items():
        for stem in ("endpoint_metrics", "contrasts"):
            write_csv(output / f"{name}_primary_{stem}.csv", table[stem].loc[primary_mask(table[stem])])
    write_json(output / "verification.json", verification)
    generate_tables(generated, admission, tables["repeated"]["contrasts"], overlap)
    generate_figure(generated, tables["repeated"]["contrasts"])
    assay.verify_hashes(root, source_hashes)
    write_json(output / "traceability.json", {"source_files": source_hashes,
               "generated_sha256": {path.name: digest(path) for path in generated.iterdir() if path.is_file()},
               "report_sha256": {path.name: digest(path) for path in output.iterdir() if path.is_file()},
               "independent_recomputation": "Primary ESM AP/AUROC and construction point summaries only; bootstrap uses the sealed analysis implementation",
               "publication_readiness_claimed": False})
    return verify_report(root)


def verify_report(root: Path) -> dict:
    record = assay.read_json(root / OUTPUT / "traceability.json")
    for base, key in ((root, "source_files"), (root / GENERATED, "generated_sha256"), (root / OUTPUT, "report_sha256")):
        assay.verify_hashes(base, record[key])
    for directory, key, extra in ((GENERATED, "generated_sha256", set()), (OUTPUT, "report_sha256", {"traceability.json"})):
        if set(assay.inventory(root / directory, root / directory)) != set(record[key]) | extra:
            raise ValueError("Report contains unexpected or missing outputs")
    return {"status": "verified", "generated_files": len(record["generated_sha256"]),
            "report_files": len(record["report_sha256"]), "publication_readiness_claimed": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps((build if args.command == "build" else verify_report)(args.root.resolve()), indent=2))


if __name__ == "__main__":
    main()
