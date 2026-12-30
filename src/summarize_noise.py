"""Check first-draw replay for each case and summarize paired noise draws without pooling phantoms."""
import argparse
import csv
from pathlib import Path
import numpy as np

from repeat_noise import BASE, CASES, DRAW, FIELDS, SEEDS, NAMES, config, verified_data
from summarize_controls import ORIGINAL, PAIRS, original_arrays, matrix, stats
from summarize_gamma import read, sha256, require
from evaluation_protocol import save_json


def summarize(folder, data_id):
    refs,_=original_arrays()
    methods=(*ORIGINAL,*NAMES)
    result=dict(draws=list(DRAW),n_cases=200,inputs={},max_replay_error={},scores={},differences={})
    joined=[]
    for name in ("primary",*NAMES):
        path=folder/f"draws_{name}.json"
        source=read(path)
        require(source["config"]==config(name,folder,data_id),"Noise study inputs changed")
        result["inputs"][path.name]=sha256(path)
        rows=source["cases"]
        labels=ORIGINAL if name=="primary" else [name]
        seeds=(None,) if name=="primary" else SEEDS
        if name!="primary":
            refs[name],_=matrix(folder,name,data_id)
        lookup={(x["model"],x["case"],x["draw"],x["seed"]):x for x in rows}
        require(len(lookup)==len(rows)==len(labels)*len(DRAW)*len(CASES)*len(seeds),"Missing or duplicate rows")
        for m in labels:
            d=result["scores"][m]={}
            for j in DRAW:
                d[str(j)]={}
                for k in FIELDS:
                    x=np.array([[lookup[m,c,j,s][k] for c in CASES] for s in seeds])
                    require(np.all(x>=0) and np.isfinite(x).all(),"Invalid metric")
                    if j==0:
                        max_error=float(np.max(np.abs(x-refs[m][.05,"id"][k])))
                        result["max_replay_error"][m+"_"+k]=max_error
                        require(max_error<1e-5,f"{m}, {k} primary realization mismatch {max_error}")
                    d[str(j)][k]=stats(x)
        joined.extend(rows)
    for m,r in PAIRS:
        result["differences"][m+"_vs_"+r]={
            k:[result["scores"][m][str(j)][k]["mean"]-result["scores"][r][str(j)][k]["mean"] for j in DRAW]
            for k in FIELDS}
    require(len(joined)==19000,"Wrong number of scores")
    result["n_records"]=len(joined)
    return result,joined


def export(folder):
    result,rows=summarize(folder,verified_data())
    path=folder/"noise_cases.csv"
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=["model","seed","case","draw",*FIELDS])
        w.writeheader()
        w.writerows(rows)
    result["csv_sha256"]=sha256(path)
    save_json(folder/"noise_summary.json",result)
    print("Largest first-draw difference:",max(result["max_replay_error"].values()))
    for name,group in result["differences"].items():
        print(name, [round(v,5) for v in group[FIELDS[0]]])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=BASE)
    export(p.parse_args().folder)
