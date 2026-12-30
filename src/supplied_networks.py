"""Supplementary test on actual supplied synthetic k-space. Reuse all locked checkpoints."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch

from evaluate_controls import (load_models, predict, features, ratios, BASE, NAMES,
                               ROOT, CASES, METRICS, SEEDS, sources, verified_data)
from gamma_shifts import archive_replay, encode
from gamma_sensitivity import load_encoder, UNetRefiner
from supplied_nlls import raw, signature, manifest, BOUNDS
from evaluation_protocol import save_json
from summarize_controls import ORIGINAL, stats
from summarize_gamma import require, read, sha256
from utils import rRMSE_per_param

ALL=(*ORIGINAL,*NAMES)


def provenance(folder,name,data_id):
    data = dict(test_sha256=data_id,model=name,source=sha256(Path(__file__)),torch=str(torch.__version__),
                numpy=str(np.__version__),n_cases=len(CASES))
    if name=="primary":
        study=read(ROOT/"runs"/"gamma_five"/"manifest.json")
        files=[ROOT/"checkpoints"/k for k in study["sha256"] if k.endswith(".pt")]
        require(len(files)==4 and all(sha256(f)==study["sha256"][f.name] for f in files),"Primary model changed")
        data.update(original=study["run_id"],helper=sha256(ROOT/"src"/"gamma_shifts.py"))
    else:
        _,selected=load_models(folder,name)
        data.update(selected=selected,sources=sources())
    return data


def original_models():
    result={}
    for m in ("cnn","mlp"):
        encoder,path=load_encoder(m,"cpu")
        net=UNetRefiner()
        net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        result[m]=(encoder.eval(),net.eval())
    return result


def infer(name,nets,image):
    if name=="primary":
        for m,(encoder,ref) in nets.items():
            latent,_=encode(encoder,m,image,"cpu")
            a,b=archive_replay(latent,ref,"cpu")
            yield m,None,np.stack(a,axis=-1)
            yield m+"_ref",None,np.stack(b,axis=-1)
    else:
        a=ratios(image) if name=="optim" else features(image)
        x=torch.from_numpy(np.ascontiguousarray(a[None]))
        for seed,net in nets.items():
            yield name,seed,predict(net,x,name)


@torch.inference_mode()
def evaluate(folder,name,data_id):
    output=folder/f"supplied_{name}.json"
    config=provenance(folder,name,data_id)
    if output.exists():
        require(read(output)["config"]==config,"Mismatched existing results")
        return
    nets=original_models() if name=="primary" else load_models(folder,name)[0]
    rows=[]
    for i,c in enumerate(CASES,1):
        image,p,t=raw(c)
        for m,seed,est in infer(name,nets,image):
            values=rRMSE_per_param(*np.moveaxis(est,-1,0),*np.moveaxis(p,-1,0),t)
            require(all(np.isfinite(v) and v>=0 for v in values.values()),"Invalid scores")
            rows.append(dict(case=c,model=m,seed=seed,**values))
        if i%40==0:
            print(name,i,flush=True)
    require(len(rows)==(800 if name=="primary" else 1000),"Incomplete results")
    save_json(output,dict(config=config,cases=rows))


def summarize(folder):
    config=manifest()
    fitted=read(folder/"supplied_nlls.json")
    require(fitted["manifest"]==config and len(fitted["cases"])==400,"Invalid regression results")
    data_id=config["test_sha256"]
    inputs=["supplied_nlls.json"]
    rows=[dict(r,seed=None) for r in fitted["cases"]]
    for name in ("primary",*NAMES):
        inputs.append(f"supplied_{name}.json")
        d=read(folder/inputs[-1])
        require(d["config"]==provenance(folder,name,data_id),"Changed inputs or weights")
        rows.extend(d["cases"])
    require(len(rows)==4200,"Missing scores")
    summary=dict(n_cases=200,n_records=len(rows),test_sha256=data_id,scores={},failures={},
                 inputs={s:sha256(folder/s) for s in inputs})
    for m in (*ALL,*BOUNDS):
        values=[]
        for seed in (SEEDS if m in NAMES else (None,)):
            subset=[r for r in rows if (r["model"],r["seed"])==(m,seed)]
            require([r["case"] for r in subset]==CASES,"Unpaired subjects")
            for row in subset:
                a=(row["f_tumor"]+row["Dt_tumor"]+row["Dstar_tumor"])/3
                b=(row["f_nontumor"]+row["Dt_nontumor"])/2
                require(abs(a-row["composite_tumor"])<1e-12 and abs(a+b-row["composite_total"])<1e-12,
                        "Wrong composite arithmetic")
            if m in BOUNDS:
                summary["failures"][m]=sum(r["fallbacks"] for r in subset)
                require(sum(r["voxels"] for r in subset)==3274203,"Wrong tissue voxel count")
            values.append(subset)
        summary["scores"][m]={k:stats([[r[k] for r in group] for group in values]) for k in METRICS}
    return summary, rows


def export(folder):
    result,rows=summarize(folder)
    path=folder/"supplied_cases.csv"
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=["case","model","seed",*METRICS,"voxels","fallbacks"])
        writer.writeheader()
        writer.writerows(rows)
    result["csv_sha256"]=sha256(path)
    save_json(folder/"supplied_summary.json",result)
    print("Verified supplied test data",[(m, round(x["composite_total"]["mean"],5)) for m,x in result["scores"].items()])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=BASE)
    p.add_argument("--model",nargs="+",choices=("primary",*NAMES),default=["primary",*NAMES])
    p.add_argument("--summarize",action="store_true")
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    if args.summarize:
        export(args.folder)
    else:
        verified_data()
        data_id=signature()
        for m in args.model:
            evaluate(args.folder,m,data_id)
