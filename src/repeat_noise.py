"""Five paired Rician noise realizations at SNR 20 with frozen network checkpoints."""
import argparse
import csv
from pathlib import Path
import time
import numpy as np
import torch
from evaluate_controls import BASE, CASES, SEEDS, NAMES, ROOT, DATA_DIR, load_models, verified_data
from evaluation_protocol import require_s0, AVG_S0, save_json, noisy_signal
from summarize_gamma import read, sha256, require
from supplied_networks import original_models, infer, provenance
from utils import rRMSE_per_param

DRAW=range(5)
FIELDS=("composite_total","composite_tumor")


def noisy(case,j,clean):
    require(case in CASES and j in DRAW,"Unknown case or draw")
    rng=np.random.RandomState(case*10000+7+100*j)
    std=.05*require_s0()
    real,imag=(rng.normal(0.,std,clean.shape) for _ in range(2))
    return np.sqrt((clean+real)**2+imag**2)


def config(name,folder,data_id):
    meta=provenance(folder,name,data_id)
    meta.update(noise_code=sha256(Path(__file__)),sigma=.05,avg_S0=AVG_S0,
                seed="10000*case + 7 + 100*j",draws=list(DRAW))
    return meta


@torch.inference_mode()
def run(name,folder,data_id):
    meta=config(name,folder,data_id)
    target=folder/f"draws_{name}.json"
    temp=target.with_suffix(".partial.json")
    if target.exists():
        require(read(target)["config"]==meta,"Different finished evaluation")
        return
    rows=[]
    if temp.exists():
        partial=read(temp)
        require(partial["config"]==meta,"Incompatible partial results")
        rows=partial["cases"]
    nets=original_models() if name=="primary" else load_models(folder,name)[0]
    size=len(DRAW)*(4 if name=="primary" else 5)
    n=len(rows)//size
    require(len(rows)==n*size and all(row["case"]==CASES[i//size] for i,row in enumerate(rows)),
            "Incomplete saved case")
    start=time.monotonic()
    print("Noise repeats",name,"resuming after",n,flush=True)
    for i,c in enumerate(CASES[n:],n+1):
        gt,p,t=(np.load(DATA_DIR/f"{c:04d}_{tag}.npy",allow_pickle=False)
                for tag in ("gtDWIs","IVIMParam","TissueType"))
        clean=np.abs(gt).astype(np.float64)
        for j in DRAW:
            image=noisy(c,j,clean)
            if j==0:
                require(np.array_equal(image,noisy_signal(gt,c,.05)),"Wrong primary realization")
            for model,seed,y in infer(name,nets,image):
                score=rRMSE_per_param(*np.moveaxis(y,2,0),*np.moveaxis(p.real,2,0),t)
                require(all(np.isfinite(x) and x>=0 for x in score.values()),"Invalid prediction")
                rows.append(dict(model=model,seed=seed,case=c,draw=j,**{k:score[k] for k in FIELDS}))
        if i%10==0:
            require(len(rows)==size*i,"Wrong case count")
            save_json(temp,dict(config=meta,cases=rows))
            print(name,i,"of 200",round(time.monotonic()-start),"s",flush=True)
    require(len(rows)==200*size,"Missing realizations")
    save_json(target,dict(config=meta,cases=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=BASE)
    p.add_argument("--model",nargs="+",choices=("primary",*NAMES),default=["primary",*NAMES])
    p.add_argument("--threads",type=int,default=3)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    data_id=verified_data()
    for name in args.model:
        run(name,args.folder,data_id)
