"""Independent CPU diagnostic across the eight seed-42 retrainings. No fitting or selection."""
import csv
import numpy as np
import torch
from evaluation_protocol import CASES, DATA_DIR, ROOT, save_json, noise_components
from gamma_multiseed import data_digest, job_name
from gamma_shifts import (BASE, CONDITIONS, RECOVERY, archive_replay, encode, compute_case_metrics,
                          summaries, record_fields, compute_rim_core_masks, make_condition_params,
                          forward_ivim_signal)
from gamma_sensitivity import UNetRefiner, denormalize_params, load_encoder
from summarize_gamma import METRICS, MODELS, GAMMAS, read, verified_run, sha256, require

OUT = BASE / "seed42_review"


def load_refiner(path):
    net = UNetRefiner()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return net.eval()


def inputs(c):
    y=np.abs(np.load(DATA_DIR/f"{c:04}_gtDWIs.npy")).astype(float)
    t=np.load(DATA_DIR/f"{c:04}_TissueType.npy")
    p=np.load(DATA_DIR/f"{c:04}_IVIMParam.npy")
    re,im=noise_components(c,.05,y.shape)
    mask=t==8
    rim,core=compute_rim_core_masks(mask)
    for cond in CONDITIONS:
        gt=make_condition_params(p,t,cond)
        image=y.copy()
        if cond!="id":
            signals=forward_ivim_signal(y[:,:,:1],gt)
            if cond=="ood_background":
                image=signals
            else:
                image[mask]=signals[mask]
        yield cond,t,gt,rim,core,np.sqrt((image+re)**2+im**2)


@torch.inference_mode()
def main():
    manifest=read(BASE/"manifest.json")
    require(data_digest(DATA_DIR)==manifest["data_sha256"],"Changed input files")
    archive=ROOT/"runs"/"overnight_checks"/"ood_evaluation.json"
    cpu=read(archive)
    summary=dict(scope="seed42_only",device="cpu",run_id=manifest["run_id"],
                 reference=sha256(archive),models={})
    rows=[]
    maxdiff=0.
    for m in MODELS:
        encoder,ref=load_encoder(m,"cpu")
        baseline=load_refiner(ref)
        learned={}
        for order,g in [("paired",x) for x in GAMMAS]+[("original_order",5)]:
            verified_run(BASE,manifest,m,order,42,g)
            tag=job_name(m,42,g,order)
            learned[tag]=load_refiner(BASE/"checkpoints"/(tag+".pt"))
        for i,c in enumerate(CASES):
            for cond,t,gt,rim,core,image in inputs(c):
                raw,z=encode(encoder,m,image,"cpu")
                a,b=archive_replay(raw,baseline,"cpu")
                models={"stage1":a,"original":b}
                for name,net in learned.items():
                    models[name]=[v[0,0].numpy() for v in denormalize_params(net(z))]
                truth=np.moveaxis(gt,2,0)
                for tag,est in models.items():
                    score=compute_case_metrics(*est,*truth,t)
                    row=dict(encoder=m,run=tag,case=c,condition=cond,**{k:float(score[k]) for k in METRICS})
                    if tag in ("stage1","original"):
                        earlier=cpu["conditions"][cond][m if tag=="stage1" else m+"_ref"]
                        maxdiff=max(maxdiff,max(abs(row[k]-earlier[k]["per_patient"][i]) for k in METRICS))
                    if cond=="ood_heterogeneous":
                        for key,y,v in zip(RECOVERY,est,truth):
                            row[key]=float((y[rim].mean()-y[core].mean())/(v[rim].mean()-v[core].mean()))
                    rows.append(row)
            if (i+1)%20==0:
                print(m,i+1,"/200 max CPU difference",maxdiff,flush=True)
        stats={}
        for tag in ("stage1","original",*learned):
            records=[r for r in rows if r["encoder"]==m and r["run"]==tag]
            require([(r["case"],r["condition"]) for r in records]==[(c,k) for c in CASES for k in CONDITIONS],
                    "Incomplete shifted results")
            stats[tag]=summaries(records)
        summary["models"][m]={k:record_fields(v,stats["stage1"]) for k,v in stats.items()}
    require(maxdiff<1e-5 and len(rows)==12000,"Unexpected CPU replay mismatch or count")
    summary["max_case_gap_against_cpu_replay"]=maxdiff
    OUT.mkdir(exist_ok=True,parents=True)
    csvfile=OUT/"cpu_shift_cases.csv"
    with csvfile.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])+list(RECOVERY))
        w.writeheader()
        w.writerows(rows)
    summary["csv_sha256"]=sha256(csvfile)
    save_json(OUT/"cpu_shift_summary.json",summary)
    print("Completed separate seed 42 CPU diagnostic",flush=True)


if __name__=="__main__":
    main()
