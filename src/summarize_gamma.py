"""Validate and aggregate a complete paired sweep without loading any model code."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, stdev, pstdev

from evaluation_protocol import NOISE, ROOT, save_json

MODELS = ("cnn", "mlp")
SEEDS = (42, 123, 456, 789, 2026)
GAMMAS = (2, 5, 10)
METRICS = ("composite_total", "composite_tumor", "Dstar_tumor", "f_tumor", "Dt_tumor",
           "f_nontumor", "Dt_nontumor")
SPLITS = ("validation", "test_snr20")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_means(record, split):
    cases = record[split + "_cases"]
    first = 601 if split == "validation" else 801
    require([c["case"] for c in cases] == list(range(first, first + 200)), "Invalid case set or order")
    means = {}
    for key in METRICS:
        vals = [c[key] for c in cases]
        require(all(math.isfinite(x) and x >= 0 for x in vals), f"Invalid {key} scores")
        stored = record[split][key]
        means[key] = fmean(vals)
        require(stored["n"] == 200 and math.isclose(means[key], stored["mean"], abs_tol=1e-12)
                and math.isclose(pstdev(vals), stored["std"], abs_tol=1e-12), f"Invalid {split} {key} summary")
    for c in cases:
        tumor = (c["f_tumor"] + c["Dt_tumor"] + c["Dstar_tumor"]) / 3
        total = tumor + (c["f_nontumor"] + c["Dt_nontumor"]) / 2
        require(math.isclose(tumor, c["composite_tumor"], abs_tol=1e-12)
                and math.isclose(total, c["composite_total"], abs_tol=1e-12), "Invalid composite")
    means["non_tumor"] = (means["f_nontumor"] + means["Dt_nontumor"]) / 2
    return means


def verified_run(folder, manifest, model, order, seed, gamma):
    name = f"{model}_{order}_s{seed}_g{gamma}"
    run = read(folder / (name + ".json"))
    require((run["model"], run["order"], run["seed"], run["gamma"], run["run_id"]) ==
            (model, order, seed, gamma, manifest["run_id"]), "Wrong run identity " + name)
    hashes = manifest["initialization"][model]
    expected = hashes["paired"][str(seed)] if order == "paired" else hashes["original_order"]
    require(run["initial_sha256"] == expected, "Incorrect initialization " + name)
    require(sha256(folder / "checkpoints" / (name + ".pt")) == run["checkpoint_sha256"],
            "Checkpoint changed " + name)
    hist = run["history"]
    require([r["epoch"] for r in hist] == list(range(5, 201, 5)), "Incomplete history " + name)
    require(all(math.isfinite(x[k]) and x[k] >= 0 for x in hist for k in ("train_loss", "val_composite_total")),
            "Invalid loss " + name)
    best = min(hist, key=lambda r: r["val_composite_total"])
    means = {split: verified_means(run, split) for split in SPLITS}
    require(best["epoch"] == run["best_epoch"] and
            abs(best["val_composite_total"] - means["validation"]["composite_total"]) <= 1e-6,
            "Checkpoint does not match the validation minimum " + name)
    return dict(seed=seed, gamma=gamma, order=order, best_epoch=best["epoch"],
                initial_sha256=expected, checkpoint_sha256=run["checkpoint_sha256"], **means)


def aggregate(runs):
    """The unit of replication is a seed. Each observation is the mean of 200 cases."""
    groups, contrasts = {}, {}
    require(len(runs) == 15 and all(r["order"] == "paired" for r in runs), "Expected 15 paired runs")
    by_pair = {(r["seed"], r["gamma"]): r for r in runs}
    require(set(by_pair) == {(s, g) for s in SEEDS for g in GAMMAS}, "Missing or duplicated pair")
    for seed in SEEDS:
        require(len({by_pair[seed, g]["initial_sha256"] for g in GAMMAS}) == 1, "Unpaired initializations")
    require(len({by_pair[s, 5]["initial_sha256"] for s in SEEDS}) == 5, "Repeated seed initialization")
    for gamma in GAMMAS:
        groups[str(gamma)] = {}
        for split in SPLITS:
            values = {}
            for metric in METRICS + ("non_tumor",):
                scores = [by_pair[s, gamma][split][metric] for s in SEEDS]
                values[metric] = dict(mean=fmean(scores), sd=stdev(scores))
            groups[str(gamma)][split] = values
    for a, b in ((10, 2), (2, 5), (10, 5)):
        key = f"{a}_minus_{b}"
        contrasts[key] = {}
        for split in SPLITS:
            contrasts[key][split] = {}
            for metric in METRICS + ("non_tumor",):
                d = [by_pair[s, a][split][metric] - by_pair[s, b][split][metric] for s in SEEDS]
                contrasts[key][split][metric] = dict(mean=fmean(d), sd=stdev(d),
                    lower=sum(x < 0 for x in d), higher=sum(x > 0 for x in d), by_seed=d)
    return groups, contrasts


def summarize(folder):
    manifest = read(folder / "manifest.json")
    identity = dict(manifest)
    run_id = identity.pop("run_id")
    require(hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest() == run_id,
            "Manifest was modified")
    require(manifest["seeds"] == list(SEEDS) and manifest["gammas"] == list(GAMMAS)
            and manifest["epochs"] == 200 and manifest["batch_size"] == 1 and manifest["lr"] == 1e-4
            and manifest["optimizer"] == "Adam" and manifest["training_order"] == "ascending"
            and manifest["test_sigma"] == 0.05 and manifest["noise"] == NOISE
            and manifest["split"] == [[1, 600], [601, 800], [801, 1000]], "Unexpected protocol")
    jobs = [f"{m}_paired_s{s}_g{g}" for m in MODELS for s in SEEDS for g in GAMMAS]
    jobs.extend(f"{m}_original_order_s42_g5" for m in MODELS)
    require(sorted(manifest["jobs"]) == sorted(jobs), "Unexpected run set")
    incomplete = [name for name in jobs if not (folder / (name + ".json")).is_file()]
    require(not incomplete, f"{len(incomplete)} of 32 jobs still missing. No report generated.")
    result = dict(manifest=manifest, sd="sample SD of five case means (ddof=1)", models={})
    for model in MODELS:
        reference = read(folder / f"{model}_reference.json")
        require(reference["model"] == model and reference["run_id"] == run_id, "Incorrect reference")
        released = {k: verified_means(reference, k) for k in SPLITS}
        archived = read(ROOT / "results" / f"gamma_sensitivity_{model}.json")["runs"]["released_gamma5"]
        for split in SPLITS:
            for metric in METRICS:
                require(abs(released[split][metric] - archived[split][metric]["mean"]) <= 1e-4,
                        "Released checkpoint failed replication")
        runs = [verified_run(folder, manifest, model, "paired", s, g) for s in SEEDS for g in GAMMAS]
        check = verified_run(folder, manifest, model, "original_order", 42, 5)
        require(check["initial_sha256"] not in {r["initial_sha256"] for r in runs},
                "Original sequence did not change initialization")
        groups, contrasts = aggregate(runs)
        result["models"][model] = dict(runs=runs, groups=groups, contrasts=contrasts,
                                        original_order=check, reference=released)
    return result


def export(folder):
    result = summarize(folder)
    keys = ("composite_total", "composite_tumor", "Dstar_tumor", "non_tumor")
    with (folder / "run_means.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["encoder", "order", "seed", "gamma", "best_epoch"] +
                        [split+"_"+metric for split in SPLITS for metric in keys])
        for model, data in result["models"].items():
            for row in data["runs"] + [data["original_order"]]:
                writer.writerow([model, row["order"], row["seed"], row["gamma"], row["best_epoch"]] +
                                [row[split][metric] for split in SPLITS for metric in keys])
    save_json(folder / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "runs" / "gamma_five")
    print("Validated", export(parser.parse_args().folder)["manifest"]["run_id"])
