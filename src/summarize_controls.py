"""Validate all 48,000 case results and compute paired, case-level contrasts."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

from audit_replay import data_array
from evaluate_controls import (BASE, ROOT, CASES, SEEDS, NAMES, SCHEDULE, NOISE, METRICS, EXTRA,
                               RECOVERY, CONDITIONS, load_models, sources)
from evaluation_protocol import BENCHMARK, FULL_NOISE_LEVELS, save_json, validate_pairing
from summarize_gamma import require, read, sha256

REPLAY = ROOT / "runs" / "overnight_checks"
PAIRS = [("unet","cnn_ref"),("voxel","mlp_ref"),("optim","cnn"),("optim","mlp")]
ORIGINAL = ("cnn","mlp","cnn_ref","mlp_ref")
TOTAL, TUMOR = "composite_total", "composite_tumor"
ALPHA = .05/16
BOOT_SEED = 1241


def metrics_check(z):
    require(all(np.isfinite(v).all() for v in z.values()),"Invalid estimates")
    require(all((z[k]>=0).all() for k in METRICS),"Negative error")
    tumor = (z["f_tumor"]+z["Dt_tumor"]+z["Dstar_tumor"])/3
    nt = (z["f_nontumor"]+z["Dt_nontumor"])/2
    for key, v in ((TUMOR,tumor),("composite_nontumor",nt),(TOTAL,tumor+nt)):
        require(np.allclose(z[key],v,atol=1e-12,rtol=0),f"Incorrect {key}")


def matrix(folder,name,data_id):
    src=folder/(name+"_cases.csv")
    audit=read(folder/(name+"_evaluation.json"))
    config=audit["config"]
    require(audit["n_records"]==16000 and sha256(src)==audit["csv_sha256"], "Incomplete or changed CSV")
    require(config["name"]==name and config["seeds"]==list(SEEDS) and config["device"]=="cpu" and
            config["n_cases"]==200 and config["noise"]==NOISE and config["data_sha256"]==data_id and
            config["sources"]==sources(), "Changed paired experiment")
    _, info=load_models(folder,name)
    require(info==config["models"],"Selected model changed")
    data={key:{k:np.empty((5,200)) for k in METRICS+EXTRA+
          (RECOVERY if key[1]=="ood_heterogeneous" else ())} for key in SCHEDULE}
    with src.open(encoding="utf-8",newline="") as f:
        rows=csv.DictReader(f)
        for i,c in enumerate(CASES):
            for key in SCHEDULE:
                for j,s in enumerate(SEEDS):
                    r=next(rows)
                    require((r["model"],int(r["case"]),float(r["sigma"]),r["condition"],int(r["seed"]))==
                            (name,c,*key,s), "Incorrect order or missing observation")
                    for k,values in data[key].items():
                        values[j,i]=float(r[k])
        require(next(rows,None) is None,"Extra records")
    for z in data.values():
        metrics_check(z)
    if name in ("voxel","optim"):
        for k in (TUMOR,"f_tumor","Dt_tumor","Dstar_tumor"):
            require(np.allclose(data[.05,"id"][k],data[.05,"ood_background"][k],rtol=0,atol=1e-6),
                    "Background change affected a voxelwise estimate inside tumor")
    return data,info


def stats(x):
    a=np.asarray(x,float)
    require(a.ndim==2 and a.shape[1]==200 and a.shape[0] in (1,5) and np.isfinite(a).all(),"Invalid panel")
    run=a.mean(axis=1)
    case=a.mean(axis=0)
    return dict(mean=float(case.mean()),case_sd=float(case.std()),run_mean=run.tolist(),
                seed_sd=float(run.std(ddof=1)) if len(run)>1 else None)


def contrast(new, original, bootstrap):
    require(new.shape==(5,200) and original.shape==(1,200),"Need five comparator starts and one reference")
    delta = new.mean(axis=0)-original[0]
    draws=delta[bootstrap].mean(axis=1)
    p=float(wilcoxon(delta,alternative="two-sided").pvalue) if np.any(delta!=0) else 1.
    lower,upper=np.quantile(draws,[.025,.975])
    return dict(mean=float(delta.mean()),sd=float(delta.std()),lower=float(lower),upper=float(upper),
                p=p,adjusted_p=min(1.,16*p),significant=bool(p<ALPHA),n_lower=int((delta<0).sum()),
                n_tied=int((delta==0).sum()),seeds_lower=int((new.mean(axis=1)<original.mean()).sum()),
                by_seed=(new.mean(axis=1)-original.mean()).tolist())


def original_arrays():
    reference=read(ROOT/"results"/"benchmark_replay.json")
    for f in ("network.json","nlls_subset_results.json"):
        require(sha256(REPLAY/f)==reference["inputs"]["new"][f],"Unverified CPU input")
    checks=read(REPLAY/"shift_audit.json")
    require(sha256(REPLAY/"ood_evaluation.json")==checks["cpu_sha256"] and not checks["changed_decisions"],
            "Unverified tissue-shift replay")
    network=read(REPLAY/"network.json")
    validate_pairing(network,read(REPLAY/"nlls_subset_results.json"))
    ood=read(REPLAY/"ood_evaluation.json")
    require(network["noise"]==NOISE and network["noise_levels"]==FULL_NOISE_LEVELS and
            ood["cases"]==dict(start=801,end=1000,n=200),"Incompatible CPU replay")
    out={}
    for m in ORIGINAL:
        d={}
        for sigma in FULL_NOISE_LEVELS:
            z=data_array(network,m,sigma)
            d[sigma,"id"]={k:v[None,:] for k,v in zip(METRICS,z)}
        for c in CONDITIONS:
            fields=ood["conditions"][c][m]
            group={k:np.asarray(fields[k]["per_patient"])[None,:] for k in METRICS if k!="Dstar_nontumor"}
            if c=="id":
                require(all(np.max(np.abs(d[.05,"id"][k]-group[k]))<1e-5 for k in group),"Original ID mismatch")
            else:
                d[.05,c]=group
        out[m]=d
    return out,ood


def summarize(folder):
    data_id=read(ROOT/"runs"/"gamma_five"/"manifest.json")["data_sha256"]
    all_data,ood=original_arrays()
    result=dict(scope="exploratory_controls",noise=NOISE,data_sha256=data_id,n_cases=len(CASES),
                training_seeds=list(SEEDS),sources=sources(),alpha=ALPHA,
                bootstrap=dict(n=10000,seed=BOOT_SEED,unit="paired case",confidence=.95),
                files={},models={},scores={},shifts={},contrasts={})
    for m in NAMES:
        values,selected=matrix(folder,m,data_id)
        all_data[m]=values
        result["models"][m]=selected
        for f in (m+"_evaluation.json",m+"_cases.csv"):
            result["files"][f]=sha256(folder/f)
    for f in ("network.json","ood_evaluation.json"):
        result["files"][f]=sha256(REPLAY/f)
    for m,d in all_data.items():
        result["scores"][m]={str(s):{k:stats(z) for k,z in d[s,"id"].items() if k in METRICS}
                            for s in FULL_NOISE_LEVELS}
        a={k:stats(d[.05,k][TUMOR]) for k in CONDITIONS}
        a["background_delta"]=stats(d[.05,"ood_background"][TUMOR]-d[.05,"id"][TUMOR])
        for k in ("f_nontumor","Dt_nontumor"):
            a[k+"_ratio"]=float(d[.05,"ood_background"][k].mean()/d[.05,"id"][k].mean())
        for k in RECOVERY:
            v=(d[.05,"ood_heterogeneous"][k].mean() if m in NAMES else
               ood["heterogeneous_rim_core"][m][k[9:]]["contrast_recovery_ratio"]["mean"])
            a[k]=float(v*100)
        result["shifts"][m]=a
    sample=np.random.default_rng(BOOT_SEED).integers(0,200,(10000,200))
    for m,r in PAIRS:
        contrasts=result["contrasts"][m+"_vs_"+r]={}
        for sigma in BENCHMARK:
            contrasts[str(sigma)]=contrast(all_data[m][sigma,"id"][TOTAL],all_data[r][sigma,"id"][TOTAL],sample)
    return result


def export(folder):
    result=summarize(folder)
    path=folder/"run_means.csv"
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["model","seed","best_epoch","validation_criterion","validation_score",
                         "sigma",*METRICS])
        for m in NAMES:
            for i,seed in enumerate(SEEDS):
                info=result["models"][m][str(seed)]
                for sigma,entry in result["scores"][m].items():
                    writer.writerow([m,seed,info["best_epoch"],"reconstruction_mse" if m=="optim" else TOTAL,
                                     info["best_score"],sigma,*[entry[k]["run_mean"][i] for k in METRICS]])
    save_json(folder/"summary.json",result)
    for method,entry in result["scores"].items():
        print(method, [round(entry[str(s)][TOTAL]["mean"],5) for s in BENCHMARK])
    for key,values in result["contrasts"].items():
        print(key,"SNR 20",values["0.05"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=BASE)
    export(p.parse_args().folder)
