"""Train independent supervised comparators on cases 1–600 and select on 601–800 only."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch

from direct_ivim import create, features, targets, maps, MODELS
from evaluation_protocol import DATA_DIR, ROOT, save_json
from summarize_gamma import require, read, sha256, SEEDS
from utils import rRMSE_per_param

BASE = ROOT / "runs" / "direct_comparison"
EPOCHS, GAMMA, LR, END_LR = 40, 5, .001, .00002
FILES = ("NoisyDWIk", "IVIMParam", "TissueType")


def cache_inputs(cache):
    cache.mkdir(exist_ok=True, parents=True)
    digest = hashlib.sha256()
    for case in range(1,801):
        for tag in FILES:
            p = DATA_DIR / f"{case:04d}_{tag}.npy"
            digest.update(p.name.encode())
            digest.update(sha256(p).encode())
    config = dict(data=digest.hexdigest(), sources={name:sha256(ROOT / "src" / name)
                  for name in ("train_direct.py", "direct_ivim.py", "utils.py", "evaluation_protocol.py")},
                  numpy=str(np.__version__), torch=str(torch.__version__), seeds=list(SEEDS), models=list(MODELS),
                  train=[1,600], validation=[601,800], gamma=GAMMA, optimizer="Adam", lr=LR, end_lr=END_LR,
                  epochs=EPOCHS, validation_every=2, selection="lowest validation mean composite_total, earliest tie")
    if (cache / "manifest.json").exists():
        meta = read(cache / "manifest.json")
        require(meta["config"] == config, "Use a fresh cache after changing training inputs")
        for name,h in meta["file_hashes"].items():
            require(sha256(cache / name) == h, "Corrupt cache")
        return meta
    arrays = {}
    for key, n, ch, dtype in [("signals",800,8,"f4"),("targets",600,3,"f4"),("weights",600,1,"f4"),
                             ("truth",200,3,"f8"), ("tissue",200,1,"i2")]:
        arrays[key] = np.lib.format.open_memmap(cache / (key+".npy"), mode="w+", dtype=dtype, shape=(n,200,200,ch))
    for i in range(800):
        k, p, t = (np.load(DATA_DIR / f"{i+1:04d}_{tag}.npy", allow_pickle=False) for tag in FILES)
        require(t.shape == (200,200) and np.any(t==8) and np.isfinite(p).all(), "Invalid case")
        mag = np.abs(np.fft.ifft2(k, axes=(0,1), norm="ortho"))
        arrays["signals"][i] = features(mag)
        if i < 600:
            arrays["targets"][i], arrays["weights"][i] = targets(p,t,GAMMA)
        else:
            arrays["truth"][i-600] = p.real
            arrays["tissue"][i-600,...,0] = t
        if (i+1) % 100 == 0:
            print("Cached", i+1, "training/validation slices",flush=True)
    for a in arrays.values():
        a.flush()
    meta = dict(config=config,file_hashes={k+".npy":sha256(cache/(k+".npy")) for k in arrays})
    save_json(cache / "manifest.json", meta)
    return meta


def read_arrays(cache):
    return {k: np.load(cache/(k+".npy"),mmap_mode="c") for k in ("signals","targets","weights","truth","tissue")}


@torch.no_grad()
def validate(model, data):
    model.eval()
    rows = []
    for i in range(200):
        x = torch.from_numpy(data["signals"][600+i:601+i])
        est = maps(model(x)[0].numpy())
        p = data["truth"][i]
        tissue = data["tissue"][i,...,0]
        row = rRMSE_per_param(*np.moveaxis(est,2,0), *np.moveaxis(p,2,0), tissue)
        require(all(math.isfinite(v) for v in row.values()), "Non-finite validation score")
        rows.append(dict(case=i+601, **row))
    return float(np.mean([r["composite_total"] for r in rows])), rows


def train(name, seed, data, meta, output, threads):
    tag = f"{name}_s{seed}"
    file, final = output / (tag+".json"), output / (tag+".pt")
    progress = output / (tag+".resume")
    run = dict(model=name, seed=seed, manifest=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest(),
               threads=threads)
    if file.exists():
        saved = read(file)
        require(saved["run"] == run and saved["checkpoint_sha256"] == sha256(final), "Different run already exists")
        print(tag, "verified and skipped", flush=True)
        return
    torch.manual_seed(seed)
    net = create(name)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=END_LR)
    history, best = [], None
    if progress.exists():
        saved = torch.load(progress,map_location="cpu",weights_only=True)
        require(saved["run"]==run,"Incompatible recovery checkpoint")
        net.load_state_dict(saved["state"])
        opt.load_state_dict(saved["opt"])
        sched.load_state_dict(saved["schedule"])
        history, best = saved["history"], saved["best"]
    x, y, w = (torch.from_numpy(data[k]) for k in ("signals","targets","weights"))
    print(tag, "starting after epoch",len(history)*2,flush=True)
    for epoch in range(2*len(history)+1, EPOCHS+1):
        start=time.monotonic()
        net.train()
        total=0.
        for i in np.random.default_rng(seed*1000+epoch).permutation(600):
            opt.zero_grad(set_to_none=True)
            pred = net(x[i:i+1])
            loss = (w[i:i+1]*(pred-y[i:i+1]).square()).mean()
            loss.backward()
            opt.step()
            total += loss.item()
        require(math.isfinite(total), "Invalid loss")
        rate = opt.param_groups[0]["lr"]
        sched.step()
        if epoch % 2 == 0:
            score, rows = validate(net,data)
            history.append(dict(epoch=epoch, train=total/600, lr=rate, score=score))
            if best is None or score < best["score"]:
                best = dict(epoch=epoch,score=score,rows=rows,weights={k:v.detach().clone() for k,v in net.state_dict().items()})
            temp = progress.with_suffix(".partial")
            torch.save(dict(run=run,state=net.state_dict(),opt=opt.state_dict(),schedule=sched.state_dict(),
                            history=history,best=best), temp)
            temp.replace(progress)
        print(tag, epoch, "loss %.8f"%(total/600), "seconds %.1f"%(time.monotonic()-start),
              "" if epoch%2 else f"validation {score:.6f} best {best['epoch']}",flush=True)
    net.load_state_dict(best["weights"])
    score, rows = validate(net,data)
    require(abs(score-best["score"])<1e-9 and len(history)==EPOCHS//2 and rows==best["rows"],"Best score mismatch")
    temp = final.with_suffix(".saving")
    torch.save(best["weights"], temp)
    temp.replace(final)
    save_json(file, dict(run=run, history=history, best_epoch=best["epoch"], best_score=score, validation=rows,
                         checkpoint_sha256=sha256(final), parameters=sum(p.numel() for p in net.parameters())))
    print("Completed",tag,"selected",best["epoch"],"score",score,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--output",type=Path,default=BASE)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--worker",type=int,choices=range(3))
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    args.output.mkdir(exist_ok=True,parents=True)
    cfg = cache_inputs(args.cache)
    plan = [[("unet",42),("unet",456),("voxel",789)],
            [("unet",123),("unet",789),("voxel",2026)],
            [("voxel",42),("voxel",123),("unet",2026),("voxel",456)]]
    require(sorted(sum(plan,[]))==sorted((m,s) for m in MODELS for s in SEEDS),"Invalid design")
    mp=args.output/"manifest.json"
    if mp.exists():
        require(read(mp)==cfg,"Different output manifest")
    else:
        save_json(mp,cfg)
    arrays=read_arrays(args.cache)
    for m,s in (sum(plan,[]) if args.worker is None else plan[args.worker]):
        train(m,s,arrays,cfg,args.output,args.threads)
