"""Check the complete CPU replay against the archive without altering primary results."""
import argparse
from pathlib import Path
import numpy as np
import scipy
from scipy.spatial.distance import cdist
from scipy.stats import wilcoxon
from evaluation_protocol import (CASES, BENCHMARK, FULL_NOISE_LEVELS, METHODS, METRICS,
                                 NOISE, ROOT, save_json, validate_pairing)
from check_nlls_bounds import INTERSECTION, validate
from check_benchmark_bounds import path as restricted_file
from summarize_gamma import read, require, sha256

DEFAULT = ROOT / "runs" / "overnight_checks"


def stats(x):
    x = np.asarray(x,float)
    require(x.shape == (200,) and np.isfinite(x).all(), "Invalid score vector")
    return dict(mean=float(x.mean()), sd=float(x.std()))


def check_matrix(x):
    require(x.shape == (8,200) and np.isfinite(x).all() and (x>=0).all(), "Incomplete metric matrix")
    rec = dict(zip(METRICS,x))
    t = (rec["f_tumor"] + rec["Dt_tumor"] + rec["Dstar_tumor"])/3.
    b = (rec["f_nontumor"] + rec["Dt_nontumor"])/2.
    require(np.allclose(t,rec["composite_tumor"],atol=1e-12,rtol=0)
            and np.allclose(t+b,rec["composite_total"],atol=1e-12,rtol=0),"Composite disagreement")


def data_array(d,model,sigma):
    if model == "nlls":
        matrix = [d["nlls"][k]["per_patient"][str(sigma)] for k in METRICS]
    else:
        matrix = [d["methods"][model][k]["per_patient"][d["noise_levels"].index(sigma)] for k in METRICS]
    x = np.asarray(matrix,float)
    check_matrix(x)
    return x


def compare(folder):
    archived = ROOT / "results"
    names = ("evaluation_detailed.json", "nlls_subset_results.json","challenge_noise_characterization.json")
    files = ("network.json","nlls_subset_results.json","noise_224.json","restricted_nlls.json")
    files += tuple(restricted_file(folder,s).name for s in BENCHMARK if s!=.05)
    hashes = {"new":{f:sha256(folder/f) for f in files},"archived":{f:sha256(archived/f) for f in names}}
    prior,old_nl,noise = [read(archived/f) for f in names]
    net,nl,repeated_noise = [read(folder/f) for f in files[:3]]
    validate_pairing(net,nl)
    validate_pairing(prior,old_nl)
    require(net["noise"]==NOISE and net["noise_levels"]==FULL_NOISE_LEVELS
            and nl["noise_levels"]==old_nl["noise_levels"]==BENCHMARK,"Unmatched noise schedules")
    require(repeated_noise==noise and noise["summary"]["n_cases"]==224, "Noise replay mismatch")
    report = dict(inputs=hashes, noise=NOISE, n_cases=len(CASES), replicated_noise_cases=224,
                  numpy=np.__version__, scipy=scipy.__version__, comparisons={},paired={},alignment={})
    for m in METHODS+("nlls",):
        a,b = (old_nl,nl) if m=="nlls" else (prior,net)
        x,y = [np.array([data_array(d,m,s) for s in a["noise_levels"]]) for d in (a,b)]
        diff = np.abs(x.mean(axis=2)-y.mean(axis=2))
        report["comparisons"][m] = {k:dict(max_abs_mean_gap=float(diff[:,i].max()),
                                          max_abs_case_gap=float(abs(x[:,i]-y[:,i]).max()))
                                   for i,k in enumerate(METRICS)}
        # The archived DL export has no case IDs. Compare the full profiles before any paired test.
        gap = cdist(x[:,METRICS.index("composite_total")].T,y[:,METRICS.index("composite_total")].T)
        matched = int((gap.argmin(axis=1)==np.arange(len(CASES))).sum())
        report["alignment"][m]=dict(nearest_at_same_index=matched,max_same_distance=float(gap.diagonal().max()))
        if m!="nlls":
            require(matched==len(CASES), "Investigate archived ordering: "+m)
            for s in BENCHMARK:
                raw = data_array(net,m,s)[METRICS.index("composite_total")]
                baseline = data_array(nl,"nlls",s)[METRICS.index("composite_total")]
                p = float(wilcoxon(raw,baseline,alternative="two-sided").pvalue)
                report["paired"][f"{m}_{s}"]=dict(wins=int((raw<baseline).sum()),p=p,
                    significant=p<.05/16, difference=stats(raw-baseline))
    input_hashes = set()
    report["bounds_check"] = {}
    for s in BENCHMARK:
        narrow = read(restricted_file(folder,s))
        meta = narrow["manifest"]
        require(meta["cases"]==CASES and meta["noise"]==NOISE and meta["sigma"]==s
                and meta["bounds"]==[list(a) for a in INTERSECTION], "Unexpected restricted control")
        input_hashes.add(meta["source_and_input_sha256"])
        if s!=.05:
            require(meta["sweep_script_sha256"]==sha256(ROOT/"src"/"check_benchmark_bounds.py"),
                    "Bounds sweep code changed")
        rows = narrow["rows"]
        require(len(rows)==200, "Incomplete restricted control")
        validate(rows)
        tight = np.array([[r[k] for r in rows] for k in METRICS])
        check_matrix(tight)
        wide = data_array(nl,"nlls",s)
        control = report["bounds_check"][str(s)] = dict(bounds=meta["bounds"], n_voxels=sum(r["voxels"] for r in rows),
                n_fallbacks=sum(r["fallbacks"] for r in rows), primary={},restricted={},paired_difference={})
        for i,k in enumerate(METRICS):
            control["primary"][k]=stats(wide[i])
            control["restricted"][k]=stats(tight[i])
            require(control["restricted"][k]==narrow["summary"][k], "Mismatch with restricted case mean")
            control["paired_difference"][k]=stats(tight[i]-wide[i])
        control["networks"]={}
        for m in METHODS:
            matrix=data_array(net,m,s)
            entry=control["networks"][m]={}
            for k in ("composite_total","composite_tumor"):
                i=METRICS.index(k)
                entry[k]=stats(matrix[i])
                entry[k+"_minus_restricted"]=stats(matrix[i]-tight[i])
                entry[k+"_lower"]=int((matrix[i]<tight[i]).sum())
    require(len(input_hashes)==1, "Input or software changed between noise conditions")
    report["bounds_input_sha256"] = input_hashes.pop()
    source = folder/"tumor_bounds.json"
    extra = read(source)
    records = extra["rows"]
    require(extra["noise"]==NOISE and extra["sigma"]==.05 and [r["case"] for r in records]==CASES,
            "Shifted tumor control inputs differ")
    require(all(sum(r[k] for r in records)==v for k,v in extra["sizes"].items()), "Tumor voxel counts")
    check = extra["summary"]
    for cond in ("id","ood_necrotic","ood_hypervascular","ood_heterogeneous"):
        p,r=[np.array([entry["values"][cond][name]["tumor"] for entry in records])
             for name in ("primary","restricted")]
        for label,y in (("primary",p),("restricted",r),("difference",r-p)):
            require(check[cond][label]==stats(y), "Tumor control summary mismatch")
        if cond=="id":
            for label,y in (("primary",p),("restricted",r)):
                a=report["bounds_check"]["0.05"][label]["composite_tumor"]
                require(np.isclose(a["mean"],y.mean(),atol=1e-12,rtol=0), "Tumor control discrepancy")
    report["tumor_control"] = dict(sizes=extra["sizes"],summary=check)
    report["inputs"]["new"][source.name]=sha256(source)
    report["source_sha256"]={f:sha256(ROOT/"src"/f) for f in
              ("audit_replay.py","evaluate_comprehensive.py","evaluate_nlls_parallel.py",
               "check_nlls_bounds.py","check_benchmark_bounds.py","check_tumor_bounds.py","ood_evaluation.py","evaluation_protocol.py","utils.py","PIA.py")}
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=DEFAULT)
    folder = p.parse_args().folder
    report = compare(folder)
    save_json(folder/"replication.json",report)
    print("Comparisons and control verified in", folder)
    print("Min wins",min(r["wins"] for r in report["paired"].values()))
    print("Largest paired P",max(r["p"] for r in report["paired"].values()))
    print("Restricted SNR 20 total",report["bounds_check"]["0.05"]["restricted"]["composite_total"])
