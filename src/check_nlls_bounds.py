"""Exploratory SNR 20 control. Intersect the NLLS box with the Stage 1 box.

Uses the same segmented initialization, b-values, TRF solver, tolerances and
failure rule as utils.fit_biExponential_model. Skip air because voxel fits
are independent and these voxels are excluded from all reported metrics.
"""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import curve_fit

from evaluation_protocol import CASES, DATA_DIR, METRICS, NOISE, ROOT, noisy_signal, save_json
from utils import funcBiExp, rRMSE_per_param

B = np.array([0, 5, 50, 100, 200, 500, 800, 1000])
PRIMARY = ((0.,0.,.003),(1.,.0029,.1))
INTERSECTION = ((.005,.0001,.003),(.40,.0025,.065))
SIGMA = .05
AUDIT = ROOT / "runs" / "overnight_checks"


def fit(signal, bounds=INTERSECTION):
    if not np.isfinite(signal).all() or signal[0] <= 0:
        raise ValueError("Invalid voxel")
    b = B[1:]
    high = b >= 200
    norm = signal[1:] / signal[0]
    slope, intercept = np.polyfit(b[high], np.log(np.clip(norm[high],1e-10,None)), 1)
    dt = np.clip(-slope,1e-5,.0029)
    f = np.clip(1.-np.exp(intercept),.01,.99)
    ds = np.clip(10*dt,.003,.1)
    guess = np.clip([f,dt,ds],*bounds)
    try:
        solution, _ = curve_fit(funcBiExp,b,norm,p0=guess,bounds=bounds,method="trf")
        return solution, False
    except RuntimeError:
        return guess, True


def evaluate(case):
    path = DATA_DIR / f"{case:04}"
    img = noisy_signal(np.load(f"{path}_gtDWIs.npy"),case,SIGMA)
    truth = np.load(f"{path}_IVIMParam.npy").real
    tissue = np.load(f"{path}_TissueType.npy")
    pred = np.zeros_like(truth, dtype=float)
    failed = 0
    for i,j in np.argwhere(tissue != 1):
        pred[i,j], fallback = fit(img[i,j])
        failed += int(fallback)
    scores = rRMSE_per_param(*np.moveaxis(pred,-1,0), *np.moveaxis(truth,-1,0),tissue)
    return dict(case=case,fallbacks=failed,voxels=int((tissue!=1).sum()),**scores)


def identity():
    checksum = hashlib.sha256()
    for name in ("check_nlls_bounds.py","utils.py","evaluation_protocol.py"):
        checksum.update((ROOT/"src"/name).read_bytes())
    for c in CASES:
        for suffix in ("TissueType","IVIMParam","gtDWIs"):
            checksum.update((DATA_DIR / f"{c:04}_{suffix}.npy").read_bytes())
    return dict(protocol="intersection of primary and Stage 1 bounds", noise=NOISE, sigma=SIGMA,
                bounds=[list(x) for x in INTERSECTION], cases=CASES, scipy=scipy.__version__,
                numpy=np.__version__, source_and_input_sha256=checksum.hexdigest())


def validate(rows):
    ids = [row["case"] for row in rows]
    if ids != CASES[:len(ids)]:
        raise ValueError("Unexpected case order")
    for row in rows:
        if not 0 <= row["fallbacks"] <= row["voxels"] or row["voxels"] < 1:
            raise ValueError("Invalid count")
        if not all(np.isfinite(row[k]) and row[k]>=0 for k in METRICS):
            raise ValueError("Incomplete fit")
        tumor = (row["f_tumor"]+row["Dt_tumor"]+row["Dstar_tumor"])/3.
        total = tumor + (row["f_nontumor"]+row["Dt_nontumor"])/2.
        if abs(tumor-row["composite_tumor"])>1e-12 or abs(total-row["composite_total"])>1e-12:
            raise ValueError("Inconsistent composite scores")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--output",type=Path,default=AUDIT/"restricted_nlls.json")
    a = parser.parse_args()
    meta = identity()
    rows = []
    partial = a.output.with_suffix(".partial.json")
    for file in (a.output,partial):
        if file.exists():
            cached = json.loads(file.read_bytes())
            if cached["manifest"] != meta:
                raise ValueError(f"Protocol changed. Choose a new output path instead of {file}.")
            rows = cached["rows"]
            validate(rows)
            break
    print("Completed",len(rows),"of",len(CASES),flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for row in pool.map(evaluate,CASES[len(rows):]):
            rows.append(row)
            if len(rows)%5==0:
                validate(rows)
                save_json(partial,dict(manifest=meta,rows=rows))
                print("Completed",len(rows),"of",len(CASES),flush=True)
    if len(rows)!=len(CASES):
        raise ValueError("Incomplete evaluation")
    validate(rows)
    summary = {k:dict(mean=float(np.mean([r[k] for r in rows])), sd=float(np.std([r[k] for r in rows])))
               for k in METRICS}
    save_json(a.output,dict(manifest=meta,rows=rows,summary=summary))
    print("Restricted NLLS", summary["composite_total"])


if __name__ == "__main__":
    main()
