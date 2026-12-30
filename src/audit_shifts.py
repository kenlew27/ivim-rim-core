"""Cross-check CPU shift results against the archive and optional seed-42 replay.

No training or checkpoint selection. The 72 corrected tests concern the original
estimators only. The additional eight fits provide descriptive sensitivity checks.
"""
import argparse
import csv
import math
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

from evaluation_protocol import require_s0, CASES, ROOT, save_json
from summarize_gamma import GAMMAS, METRICS, MODELS, read, require, sha256, verified_run

CONDITIONS = ("id", "ood_necrotic", "ood_hypervascular", "ood_heterogeneous", "ood_background")
COMPOSITES = ("composite_total", "composite_tumor", "composite_nontumor")
PAIRS = ("cnn_vs_nlls", "mlp_vs_nlls", "cnn_ref_vs_nlls", "mlp_ref_vs_nlls",
         "cnn_ref_vs_cnn", "mlp_ref_vs_mlp")
AUDIT = ROOT / "runs" / "overnight_checks"
SWEEP = ROOT / "runs" / "gamma_five"
CPU = AUDIT / "ood_evaluation.json"
ARCHIVE = ROOT / "results" / "ood_evaluation.json"


def validate_scores(x):
    for k in METRICS:
        require(x[k].shape == (200,) and np.isfinite(x[k]).all() and (x[k] >= 0).all(), k)
    tumor = (x["f_tumor"] + x["Dt_tumor"] + x["Dstar_tumor"]) / 3
    tissue = (x["f_nontumor"] + x["Dt_nontumor"]) / 2
    for name, expected in zip(COMPOSITES, (tumor + tissue, tumor, tissue)):
        if name in x:
            np.testing.assert_allclose(x[name], expected, atol=1e-12, rtol=0)


def compare(archive, cpu):
    results = []
    largest = 0.
    for data in (archive, cpu):
        require(data["cases"] == {"start": 801, "end": 1000, "n": 200}, "Unexpected cohort")
        require(data["noise"] == dict(sigma=.05, snr=20, avg_S0=require_s0(), seed_formula="case*10000 + 7"),
                "Unexpected noise")
        tests = {}
        for cond in CONDITIONS:
            arrays = {}
            for model in ("cnn", "mlp", "cnn_ref", "mlp_ref", "nlls"):
                fields = data["conditions"][cond][model]
                arrays[model] = {k: np.asarray(fields[k]["per_patient"]) for k in METRICS + (COMPOSITES[2],)}
                validate_scores(arrays[model])
                for k in COMPOSITES:
                    x = arrays[model][k]
                    for stat, val in (("mean", x.mean()), ("std", x.std())):
                        require(math.isclose(fields[k][stat], val, abs_tol=1e-12), "Composite mismatch")
                    difference = abs(archive["conditions"][cond][model][k]["mean"] - fields[k]["mean"])
                    largest = max(largest, difference)
            if cond == "id":
                continue
            for pair in PAIRS:
                a, b = pair.split("_vs_")
                for k in COMPOSITES:
                    x, y = arrays[a][k], arrays[b][k]
                    p = float(wilcoxon(x, y).pvalue)
                    wins = int((x < y).sum())
                    prev = data["statistical_tests"][cond][pair][k]
                    require(math.isclose(p, prev["p_value"], rel_tol=1e-8)
                            and wins == prev["wins_out_of_200"], "Inconsistent paired test")
                    tests["/".join((cond, pair, k))] = dict(p=p, wins=wins, ties=int((x == y).sum()),
                                                          significant=p < .05 / 72)
        require(len(tests) == 72, "Missing comparisons")
        results.append(tests)
    a, b = results
    return dict(max_composite_mean_gap=largest, alpha=.05/72,
                changed_decisions=sum(a[k]["significant"] != b[k]["significant"] for k in a),
                changed_counts=sum(a[k]["wins"] != b[k]["wins"] for k in a),
                tests={k: dict(original=a[k], cpu=b[k]) for k in a})


def check_seed42(cpu):
    folder = SWEEP / "seed42_review"
    report = read(folder / "cpu_shift_summary.json")
    csv_path = folder / "cpu_shift_cases.csv"
    manifest = read(SWEEP / "manifest.json")
    require(report["scope"] == "seed42_only" and report["device"] == "cpu" and
            report["run_id"] == manifest["run_id"] and report["csv_sha256"] == sha256(csv_path)
            and report["reference"] == sha256(CPU), "Wrong diagnostic or inputs")
    grouped = defaultdict(list)
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            grouped[row["encoder"], row["run"], row["condition"]].append(row)
    out = {}
    max_gap = 0.
    for model in MODELS:
        out[model] = {}
        control = cpu["conditions"]["ood_hypervascular"][model]["composite_tumor"]["per_patient"]
        runs = {"stage1": None, "original": None}
        for order, g in [("paired", g) for g in GAMMAS] + [("original_order", 5)]:
            verified_run(SWEEP, manifest, model, order, 42, g)
            tag = f"{model}_{order}_s42_g{g}"
            runs[tag] = read(SWEEP / (tag + ".json"))["test_snr20_cases"]
        for tag, reference in runs.items():
            fields = report["models"][model][tag]
            scores = {}
            for cond in CONDITIONS:
                rows = grouped.pop((model, tag, cond))
                require([int(r["case"]) for r in rows] == CASES, "Incomplete or misordered cases")
                x = {k: np.asarray([float(r[k]) for r in rows]) for k in METRICS}
                validate_scores(x)
                scores[cond] = x
                if reference is None:
                    method = model if tag == "stage1" else model + "_ref"
                    expected = cpu["conditions"][cond][method]
                    max_gap = max(max_gap, *(float(np.max(np.abs(x[k] - expected[k]["per_patient"])))
                                              for k in METRICS))
                if cond == "ood_heterogeneous":
                    for k in ("recovery_f", "recovery_Dt", "recovery_Dstar"):
                        value = 100 * np.mean([float(r[k]) for r in rows])
                        require(math.isclose(value, fields[k], abs_tol=1e-10), "Contrast recovery mismatch")
            tumor = {k.removeprefix("ood_"): s["composite_tumor"] for k, s in scores.items()}
            values = {k: v.mean() for k, v in tumor.items()}
            values["tumor_delta"] = values["background"] - values["id"]
            values["hyper_delta"] = values["hypervascular"] - np.mean(control)
            values["f_fold"] = scores["ood_background"]["f_nontumor"].mean() / scores["id"]["f_nontumor"].mean()
            for k, value in values.items():
                tolerance = 1e-5 if k == "hyper_delta" else 1e-12
                require(math.isclose(value, fields[k], abs_tol=tolerance), f"Incorrect {tag} {k}")
            if tag == "stage1":
                baseline = tumor["hypervascular"]
                continue
            delta = tumor["hypervascular"] - baseline
            entry = dict(higher=int((delta > 0).sum()), lower=int((delta < 0).sum()),
                         ties=int((delta == 0).sum()), mean_difference=float(delta.mean()))
            require(math.isclose(entry["mean_difference"], fields["hyper_delta"], abs_tol=1e-12),
                    "Unpaired hypervascular comparison")
            if reference is not None:
                gaps = [np.abs(scores["id"][k] - [r[k] for r in reference]) for k in METRICS]
                entry["max_id_metric_gap_vs_training_device"] = float(np.max(gaps))
                entry["total_mean_gap_vs_training_device"] = float(scores["id"]["composite_total"].mean()
                                                - np.mean([r["composite_total"] for r in reference]))
            out[model][tag] = entry
    require(not grouped and max_gap < 1e-5 and math.isclose(max_gap, report["max_case_gap_against_cpu_replay"],
            abs_tol=1e-12), "Unexpected observations or reference discrepancy")
    return dict(scope="seed42_only", n_rows=12000, csv_sha256=sha256(csv_path),
                max_case_gap_against_cpu_replay=max_gap, hypervascular_vs_stage1=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed42", action="store_true", help="Also audit the optional single-seed CPU replay")
    args = p.parse_args()
    cpu = read(CPU)
    result = compare(read(ARCHIVE), cpu)
    result.update(archive_sha256=sha256(ARCHIVE), cpu_sha256=sha256(CPU))
    if args.seed42:
        result["diagnostic"] = check_seed42(cpu)
    target = AUDIT / ("shift_audit_seed42.json" if args.seed42 else "shift_audit.json")
    save_json(target, result)
    print("Verified", len(result["tests"]), "comparisons,", result["changed_decisions"],
          "decisions and", result["changed_counts"], "counts changed. Saved", target)
