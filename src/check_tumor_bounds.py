"""SNR 20 follow-up. Voxelwise NLLS under both bounds, scoring all simulated tumor phenotypes."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import numpy as np
from check_nlls_bounds import fit, PRIMARY, INTERSECTION, AUDIT
from evaluation_protocol import CASES, DATA_DIR, NOISE, noise_components, save_json
from ood_evaluation import make_condition_params, forward_ivim_signal, CONDITIONS
from summarize_gamma import require

PHENOTYPES = ("id", "ood_necrotic", "ood_hypervascular", "ood_heterogeneous")


def evaluate(case):
    prefix = DATA_DIR / f"{case:04}"
    tissue = np.load(f"{prefix}_TissueType.npy")
    refs = np.load(f"{prefix}_IVIMParam.npy").real
    gt = np.abs(np.load(f"{prefix}_gtDWIs.npy")).astype(float)
    re,im = noise_components(case,.05,gt.shape)
    tumor = tissue==8
    background = (tissue!=1)&~tumor
    shifted = make_condition_params(refs,tissue,"ood_background")
    require(np.array_equal(shifted[tumor],refs[tumor]),"Unexpected tumor shift")
    row = dict(case=case,n_tumor=int(tumor.sum()),n_background=int(background.sum()),
               below_floor=int((shifted[background,2]<PRIMARY[0][2]).sum()),values={})
    for cond in PHENOTYPES:
        params = make_condition_params(refs,tissue,cond)
        mag = gt if cond=="id" else forward_ivim_signal(gt[:,:,:1],params)
        images = np.sqrt((mag[tumor]+re[tumor])**2+im[tumor]**2)
        truth = params[tumor]
        scales=truth.copy()
        scales[:,0]=1.
        for label,bounds in (("primary",PRIMARY),("restricted",INTERSECTION)):
            fits = [fit(y,bounds) for y in images]
            pred = np.array([item[0] for item in fits])
            err = np.sqrt(np.mean(((pred-truth)/scales)**2,axis=0))
            row["values"].setdefault(cond,{})[label] = dict(
                f=float(err[0]),Dt=float(err[1]),Dstar=float(err[2]),tumor=float(err.mean()),
                fallbacks=sum(int(item[1]) for item in fits))
    return row


def series(cases,cond,model):
    return np.asarray([r["values"][cond][model]["tumor"] for r in cases])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=3)
    a = parser.parse_args()
    narrow=json.loads((AUDIT/"restricted_nlls.json").read_bytes())
    wide=json.loads((AUDIT/"nlls_subset_results.json").read_bytes())
    require(wide["patient_indices"]==CASES and wide["noise"]==NOISE and
            [r["case"] for r in narrow["rows"]]==CASES and narrow["manifest"]["noise"]==NOISE,
            "Missing case or noise mismatch")
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows=list(pool.map(evaluate,CASES))
    require([r["case"] for r in rows]==CASES,"Missing cases")
    for label,prev in (("primary",wide["nlls"]["composite_tumor"]["per_patient"]["0.05"]),
                       ("restricted",[r["composite_tumor"] for r in narrow["rows"]])):
        np.testing.assert_allclose(series(rows,"id",label),prev,atol=1e-12,rtol=0)
    summary = {}
    for cond in PHENOTYPES:
        p,r = (series(rows,cond,label) for label in ("primary","restricted"))
        summary[cond]={k:dict(mean=float(x.mean()),sd=float(x.std()))
                       for k,x in zip(("primary","restricted","difference"),(p,r,r-p))}
        print(cond,summary[cond])
    sizes={k:sum(r[k] for r in rows) for k in ("n_tumor","n_background","below_floor")}
    save_json(AUDIT/"tumor_bounds.json",dict(noise=NOISE,sigma=.05,sizes=sizes,summary=summary,rows=rows))


if __name__=="__main__":
    main()
