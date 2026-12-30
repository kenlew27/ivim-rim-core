"""Resumable NLLS benchmark. Parallelize cases, keeping each voxel fit unchanged."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

from evaluation_protocol import (BENCHMARK, CASES, DATA_DIR, METRICS, NOISE, noisy_signal,
                                 require_test_data, run_dir, save_json, summarize_nlls,
                                 validate_pairing)
from utils import fit_biExponential_model, rRMSE_per_param


def worker_nlls(task):
    case, sigma, data_dir = task
    prefix = data_dir / f"{case:04d}"
    dwi = np.load(f"{prefix}_gtDWIs.npy")
    gt = np.load(f"{prefix}_IVIMParam.npy")
    tissue = np.load(f"{prefix}_TissueType.npy")
    noisy = noisy_signal(dwi, case, sigma)
    pred = fit_biExponential_model(noisy, np.array([0, 5, 50, 100, 200, 500, 800, 1000]))
    metrics = rRMSE_per_param(*np.moveaxis(pred, -1, 0), *np.moveaxis(gt, -1, 0), tissue)
    if not np.isfinite(list(metrics.values())).all():
        raise ValueError(f"Non-finite NLLS metrics for case {case} at {sigma}")
    return case, sigma, metrics


def empty_results(cases, levels):
    return {
        "patient_indices": cases, "noise_levels": levels, "noise": NOISE,
        "deterministic_seed": True,
        "nlls": {k: {"per_patient": {str(s): [None] * len(cases) for s in levels}}
                 for k in METRICS},
    }


def pending_tasks(results, cases, levels, data_dir):
    if (results.get("patient_indices") != cases or results["noise_levels"] != levels
            or results.get("noise") != NOISE or results.get("deterministic_seed") is not True):
        raise ValueError("Incompatible NLLS cache. Use --recompute to start a fresh run.")
    tasks = []
    for sigma in levels:
        rows = [results["nlls"][key]["per_patient"][str(sigma)] for key in METRICS]
        if any(len(row) != len(cases) for row in rows):
            raise ValueError("Invalid NLLS cache length. Use --recompute.")
        for i, case in enumerate(cases):
            if any(row[i] is None for row in rows):
                tasks.append((case, sigma, data_dir))
    return tasks


def main(default_workers=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=default_workers or min(20, os.cpu_count() or 1))
    parser.add_argument("--results-dir", type=Path, default=run_dir("results"))
    parser.add_argument("--recompute", action="store_true", help="Ignore complete and partial caches")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    path = args.results_dir / "nlls_subset_results.json"
    partial = path.with_suffix(".partial.json")
    dl_path = args.results_dir / "evaluation_detailed.json"
    dl = json.loads(dl_path.read_bytes()) if dl_path.exists() else None
    results = empty_results(CASES, BENCHMARK)
    if not args.recompute:
        if partial.exists():
            results = json.loads(partial.read_bytes())
        elif path.exists():
            previous = json.loads(path.read_bytes())
            # Legacy exports do not record the scale. Never mix them with a new run.
            if previous.get("noise") == NOISE:
                results = previous
            elif dl is not None and "noise" not in dl and "noise" not in previous:
                # A checkout includes the original matched benchmark. Validate it in memory.
                if previous["noise_levels"] != BENCHMARK:
                    raise ValueError("Incomplete legacy benchmark. Rerun both evaluations.")
                summarize_nlls(previous, dl)
                print("Verified archived results without rewriting them. For new fits, rerun DL first "
                      "or select a separate --results-dir.")
                return

    if dl is not None:
        validate_pairing(dl, results)
    tasks = pending_tasks(results, CASES, BENCHMARK, DATA_DIR)
    print(f"{len(tasks)} NLLS fits remaining across {len(BENCHMARK)} noise levels.")
    if tasks:
        require_test_data(DATA_DIR, sorted({case for case, _, _ in tasks}))
        index = {case: i for i, case in enumerate(CASES)}
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for count, (case, sigma, metrics) in enumerate(executor.map(worker_nlls, tasks), 1):
                for key, value in metrics.items():
                    results["nlls"][key]["per_patient"][str(sigma)][index[case]] = value
                if count % 10 == 0 or count == len(tasks):
                    save_json(partial, results)
                    print(f"[{count}/{len(tasks)}] saved progress", flush=True)

    summarize_nlls(results, dl)
    save_json(path, results)
    partial.unlink(missing_ok=True)
    print(f"Saved complete NLLS benchmark to {path}")


if __name__ == "__main__":
    main()
