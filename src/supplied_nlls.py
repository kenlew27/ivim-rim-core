"""Fit the original and restricted NLLS estimators to supplied test k-space, without re-noising."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import time
import numpy as np
import scipy

from evaluation_protocol import ROOT, DATA_DIR, CASES, save_json
from check_nlls_bounds import fit, PRIMARY, INTERSECTION
from summarize_gamma import read, require, sha256
from utils import rRMSE_per_param

BASE = ROOT / "runs" / "direct_comparison"
BOUNDS={"nlls":PRIMARY,"restricted":INTERSECTION}


def signature():
    h=hashlib.sha256()
    for c in CASES:
        for k in ("NoisyDWIk","IVIMParam","TissueType"):
            p=DATA_DIR/f"{c:04d}_{k}.npy"
            h.update(p.name.encode())
            h.update(sha256(p).encode())
    return h.hexdigest()


def raw(c):
    k,p,t=(np.load(DATA_DIR/f"{c:04d}_{k}.npy",allow_pickle=False) for k in
           ("NoisyDWIk","IVIMParam","TissueType"))
    mag=np.abs(np.fft.ifft2(k,axes=(0,1),norm="ortho"))
    require(mag.shape==(200,200,8) and np.isfinite(mag).all() and
            np.all(mag[t!=1,0]>0) and np.any(t==8), "Invalid slice")
    return mag,p.real,t


def calculate(args):
    c,key=args
    mag,p,t=raw(c)
    pred=np.zeros_like(p,dtype=float)
    failures=0
    for i,j in np.argwhere(t!=1):
        pred[i,j],fallback=fit(mag[i,j],BOUNDS[key])
        failures+=int(fallback)
    scores=rRMSE_per_param(*np.moveaxis(pred,-1,0),*np.moveaxis(p,-1,0),t)
    require(all(np.isfinite(v) and v>=0 for v in scores.values()),"Invalid fit")
    return dict(case=c,model=key,voxels=int((t!=1).sum()),fallbacks=failures,**scores)


def manifest():
    return dict(bounds={k:[list(x) for x in b] for k,b in BOUNDS.items()},test_sha256=signature(),
                numpy=np.__version__,scipy=scipy.__version__,cases=CASES,
                sources={k:sha256(ROOT/"src"/k) for k in ("supplied_nlls.py","check_nlls_bounds.py",
                                                          "evaluation_protocol.py","utils.py")})


def run(folder, workers):
    folder.mkdir(exist_ok=True,parents=True)
    output=folder/"supplied_nlls.json"
    temp=output.with_suffix(".partial.json")
    config=manifest()
    jobs=[(c,k) for c in CASES for k in BOUNDS]
    rows=[]
    for f in (output,temp):
        if f.exists():
            prior=read(f)
            require(prior["manifest"]==config,"Mismatched supplied-data experiment")
            rows=prior["cases"]
            require([(r["case"],r["model"]) for r in rows]==jobs[:len(rows)],"Wrong order")
            if f==output:
                require(len(rows)==400,"Incomplete final output")
                return
            break
    start=time.monotonic()
    print("Supplied test k-space fits",len(rows),"/400",flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(calculate,jobs[len(rows):]):
            rows.append(row)
            if len(rows)%4==0:
                save_json(temp,dict(manifest=config,cases=rows))
                print("Completed",len(rows),"/400",round(time.monotonic()-start),"seconds",flush=True)
    require(len(rows)==400,"Missing results")
    save_json(output,dict(manifest=config,cases=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=BASE)
    p.add_argument("--workers",type=int,default=5)
    args=p.parse_args()
    run(args.folder,args.workers)
