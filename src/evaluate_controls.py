"""Score the independent controls on fixed paired noise and 4 tissue shifts.

Each model is evaluated only after all its seeds finish validation selection.
Training uses no test cases. This script never modifies trained models.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch

from direct_ivim import create, features, maps
from evaluation_protocol import ROOT, DATA_DIR, CASES, NOISE, FULL_NOISE_LEVELS, METRICS, noise_components, save_json
from gamma_multiseed import data_digest
from ivim_optim_control import IVIMOptim, CONFIG, ratios
from ood_evaluation import (compute_rim_core_masks, make_condition_params, forward_ivim_signal, CONDITIONS,
                            compute_case_metrics)
from summarize_gamma import require, read, sha256, SEEDS
from train_direct import BASE, EPOCHS

NAMES = ("unet","voxel","optim")
EXTRA = ("composite_nontumor","bias_f_tumor","rel_bias_Dt_tumor","rel_bias_Dstar_tumor")
RECOVERY = ("recovery_f","recovery_Dt","recovery_Dstar")
SCHEDULE = [(s,"id") for s in FULL_NOISE_LEVELS] + [(.05,k) for k in CONDITIONS[1:]]


def verified(name,seed,folder):
    tag = f"{name}_s{seed}"
    state = folder / (tag+".pt")
    info = read(folder / (tag+".json"))
    run = info["run"]
    require((run["model"],run["seed"])==(name,seed) and info["checkpoint_sha256"]==sha256(state),
            f"Wrong identity or checkpoint for {tag}")
    history = info["history"]
    require(history and all(np.isfinite(h["score"]) and h["score"]>=0 for h in history), "Invalid validation history")
    selected = min(history,key=lambda h:h["score"])
    require(selected["epoch"]==info["best_epoch"] and selected["score"]==info["best_score"],"Wrong selection")
    if name=="optim":
        require(run["metadata"]["config"]==CONFIG and run["metadata"]["source"]==sha256(ROOT/"src"/"ivim_optim_control.py"),
                "Changed IVIM-NET protocol")
        require([r["epoch"] for r in history]==list(range(1,len(history)+1)) and len(history)<=CONFIG["cap"],
                "Invalid epochs")
        earliest = 1
        for i,h in enumerate(history,1):
            if h["score"]<history[earliest-1]["score"]:
                earliest=i
            if i-earliest>=CONFIG["patience"]:
                require(i==len(history),"Trained past stopping epoch")
        require(len(history)==CONFIG["cap"] or len(history)-earliest==CONFIG["patience"],"Stopped before patience")
        net = IVIMOptim()
    else:
        meta = read(folder/"manifest.json")
        require(run["manifest"]==hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest(),
                "Different training manifest")
        for k,h in meta["config"]["sources"].items():
            require(sha256(ROOT/"src"/k)==h,"Training input changed")
        require([h["epoch"] for h in history]==list(range(2,EPOCHS+1,2)) and
                [r["case"] for r in info["validation"]]==list(range(601,801)), "Invalid validation records")
        require(abs(np.mean([r["composite_total"] for r in info["validation"]])-info["best_score"])<1e-12,
                "Unexpected validation mean")
        net = create(name)
    require(info["parameters"]==sum(p.numel() for p in net.parameters()),"Parameter count mismatch")
    net.load_state_dict(torch.load(state,map_location="cpu",weights_only=True))
    return net.eval(), info


def inputs(c):
    gt = np.abs(np.load(DATA_DIR/f"{c:04d}_gtDWIs.npy")).astype(np.float64)
    truth = np.load(DATA_DIR/f"{c:04d}_IVIMParam.npy").real
    tissue = np.load(DATA_DIR/f"{c:04d}_TissueType.npy")
    tumor = tissue==8
    rim,core = compute_rim_core_masks(tumor)
    require(rim.any() and core.any() and np.array_equal(rim|core,tumor), "Invalid tumor regions")
    for sigma, condition in SCHEDULE:
        real, imag = noise_components(c,sigma,gt.shape)
        params = make_condition_params(truth,tissue,condition)
        image = gt.copy()
        if condition!="id":
            modified = forward_ivim_signal(gt[:,:,:1],params)
            if condition=="ood_background":
                require(np.allclose(modified[tumor],gt[tumor],atol=1e-12,rtol=0),"Tumor changed")
                image=modified
            else:
                image[tumor] = modified[tumor]
        noisy = np.sqrt((image+real)**2 + imag**2)
        yield sigma,condition,noisy,params,tissue,rim,core


def load_models(folder,name):
    nets, details = {}, {}
    for seed in SEEDS:
        net, info = verified(name,seed,folder)
        nets[seed]=net
        details[str(seed)]={k:info[k] for k in ("best_epoch","best_score","checkpoint_sha256","parameters")}
        details[str(seed)]["selection_sha256"]=sha256(folder/f"{name}_s{seed}.json")
    require(len({x["checkpoint_sha256"] for x in details.values()})==len(SEEDS),"Duplicate trained weights")
    return nets,details


def predict(net,x,name):
    if name=="optim":
        return net(x.reshape(-1,8))[:,:3].reshape(200,200,3).numpy()
    return maps(net(x)[0].numpy())


def case_score(est, params, tissue, rim, core, condition):
    z=compute_case_metrics(*np.moveaxis(est,2,0), *np.moveaxis(params,2,0), tissue)
    row = {k:float(z[k]) for k in METRICS+EXTRA}
    if condition=="ood_heterogeneous":
        delta = params[rim].mean(axis=0)-params[core].mean(axis=0)
        pred = est[rim].astype(float).mean(axis=0)-est[core].astype(float).mean(axis=0)
        require(np.all(np.abs(delta)>1e-12),"Indeterminate contrast")
        row.update({k:float(v) for k,v in zip(RECOVERY,pred/delta)})
    require(all(np.isfinite(v) for v in row.values()),"Nonfinite test score")
    return row


def verified_data():
    master = read(ROOT/"runs"/"gamma_five"/"manifest.json")
    require(master["noise"]==NOISE and master["data_sha256"]==data_digest(DATA_DIR),
            "The case files or noise definition differ from the original replay")
    return master["data_sha256"]


def sources():
    return {k:sha256(ROOT/"src"/k) for k in ("direct_ivim.py","train_direct.py","ivim_optim_control.py",
                 "evaluate_controls.py","ood_evaluation.py","utils.py","evaluation_protocol.py")}


@torch.inference_mode()
def evaluate(folder, name):
    data_id=verified_data()
    nets,details=load_models(folder,name)
    config=dict(name=name, seeds=list(SEEDS), models=details, data_sha256=data_id, noise=NOISE, sources=sources(),
                device="cpu", torch=str(torch.__version__), numpy=str(np.__version__),n_cases=len(CASES))
    target = folder/(name+"_evaluation.json")
    csvfile = folder/(name+"_cases.csv")
    if target.exists():
        old=read(target)
        require(old["config"]==config and sha256(csvfile)==old["csv_sha256"],"Use separate folder for changed evaluation")
        print(name,"verified previous evaluation")
        return
    keys = ["model","seed","case","sigma","condition",*METRICS,*EXTRA,*RECOVERY]
    start = time.monotonic()
    temp=csvfile.with_suffix(".partial.csv")
    count=0
    with temp.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        for i,c in enumerate(CASES,1):
            for sigma,condition,image,params,tissue,rim,core in inputs(c):
                a = ratios(image) if name=="optim" else features(image)
                x=torch.from_numpy(np.ascontiguousarray(a[None]))
                for seed,net in nets.items():
                    est=predict(net,x,name)
                    scores=case_score(est,params,tissue,rim,core,condition)
                    writer.writerow(dict(model=name,seed=seed,case=c,sigma=sigma,condition=condition,**scores))
                    count+=1
            if i%10==0:
                f.flush()
                print(name,i,"/ 200",round(time.monotonic()-start),"seconds",flush=True)
    require(count==16000,"Incomplete evaluations")
    temp.replace(csvfile)
    save_json(target,dict(config=config,csv_sha256=sha256(csvfile),n_records=count))
    print("Verified",name,count,"case scores",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=BASE)
    p.add_argument("--model",choices=NAMES,nargs="+",default=NAMES)
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    for name in args.model:
        evaluate(args.folder,name)
