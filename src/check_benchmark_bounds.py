"""Extend the exploratory SNR 20 control to all four SNRs on the same 200 cases."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import check_nlls_bounds as control
from evaluation_protocol import BENCHMARK, CASES, METRICS, save_json


def evaluate(task):
    case, sigma = task
    control.SIGMA = sigma
    return control.evaluate(case)


def path(root, sigma):
    tag = "" if sigma == .05 else f"_snr{int(1/sigma)}"
    return root / ("restricted_nlls"+tag+".json")


def run(root, workers):
    template = control.identity()
    if template["sigma"]!=.05:
        raise ValueError("Expected primary control at SNR 20")
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for sigma in [.05]+[s for s in BENCHMARK if s!=.05]:
        target = path(root,sigma)
        partial = target.with_suffix(".partial.json")
        manifest = dict(template,sigma=sigma)
        if sigma!=.05:
            manifest["sweep_script_sha256"] = digest
        rows = []
        for f in (target,partial):
            if f.exists():
                previous = json.loads(f.read_bytes())
                if previous["manifest"] != manifest:
                    raise ValueError(f"Unexpected settings at {f}")
                rows = previous["rows"]
                control.validate(rows)
                break
        print("sigma",sigma,"completed",len(rows),flush=True)
        if target.exists():
            if len(rows)!=200:
                raise ValueError("Incomplete file marked complete")
            continue
        tasks = [(c,sigma) for c in CASES[len(rows):]]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for row in pool.map(evaluate,tasks):
                rows.append(row)
                if len(rows)%5==0:
                    control.validate(rows)
                    save_json(partial,dict(manifest=manifest,rows=rows))
                    print("sigma",sigma,"completed",len(rows),flush=True)
        control.validate(rows)
        if len(rows)!=200:
            raise ValueError("Missing cases")
        summary = {k:dict(mean=float(np.mean([r[k] for r in rows])), sd=float(np.std([r[k] for r in rows])))
                   for k in METRICS}
        save_json(target,dict(manifest=manifest,rows=rows,summary=summary))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=control.AUDIT)
    p.add_argument("--workers",type=int,default=5)
    args=p.parse_args()
    run(args.folder,args.workers)
