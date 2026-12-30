"""Independent adaptation of Kaandorp et al., MRM 2021, doi:10.1002/mrm.28852.

Use the study's eight measurements, Stage 1 parameter intervals and held-out
partitions. The original abdominal training distribution and weights are not used.
The only tissue information in training is a non-air filter.
"""
import argparse
import hashlib
import math
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn

from evaluation_protocol import ROOT, DATA_DIR, save_json
from summarize_gamma import read, require, SEEDS, sha256

BASE = ROOT / "runs" / "direct_comparison"
LOW = [.005,.0001,.002,.52]
HIGH = [.400,.0025,.065,1.48]
B = [0.,5.,50.,100.,200.,500.,800.,1000.]
CONFIG = dict(low=LOW,high=HIGH,b=B,lr=3e-5,steps=500,batch=128,patience=10,cap=200,
              train=[1,600],validation=[601,800],curves_per_validation_image=128,validation_seed=1717,
              numpy=str(np.__version__),torch=str(torch.__version__))


def ratios(x):
    return (x / np.maximum(x[..., :1], 1e-8)).astype(np.float32)


class IVIMOptim(nn.Module):
    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Linear(8,8), nn.BatchNorm1d(8), nn.ELU(), nn.Dropout(.1),
                          nn.Linear(8,8), nn.BatchNorm1d(8), nn.ELU(), nn.Linear(8,1))
            for _ in range(4)])
        self.register_buffer("b",torch.tensor(B))
        self.register_buffer("lo",torch.tensor(LOW))
        self.register_buffer("span",torch.tensor(HIGH)-torch.tensor(LOW))

    def forward(self, x):
        return self.lo + self.span*torch.sigmoid(torch.cat([branch(x) for branch in self.branches], dim=1))

    def signal(self, x):
        f, dt, ds, s0 = self(x).split(1,dim=1)
        return s0*((1-f)*torch.exp(-self.b*dt)+f*torch.exp(-self.b*ds))


def samples():
    digest = hashlib.sha256()
    train, val = [], []
    rng = np.random.default_rng(CONFIG["validation_seed"])
    for c in range(1,801):
        files = [DATA_DIR/f"{c:04d}_{tag}.npy" for tag in ("NoisyDWIk","TissueType")]
        for p in files:
            digest.update(p.name.encode())
            digest.update(sha256(p).encode())
        k,t = (np.load(p,allow_pickle=False) for p in files)
        x = ratios(np.abs(np.fft.ifft2(k,axes=(0,1),norm="ortho"))[t!=1])
        require(x.ndim==2 and x.shape[1]==8 and np.isfinite(x).all(), "Invalid training slice")
        if c<=600:
            train.append(x)
        else:
            val.append(x[rng.choice(len(x),CONFIG["curves_per_validation_image"],replace=False)])
    train, val = (torch.from_numpy(np.concatenate(a)) for a in (train,val))
    meta = dict(config=CONFIG, n_train=len(train), n_val=len(val), data_sha256=digest.hexdigest(),
                source=sha256(Path(__file__)))
    return train,val,meta


@torch.no_grad()
def validate(net, val):
    net.eval()
    return (net.signal(val)-val).square().mean().item()


def train_seed(x, val, meta, seed, output):
    torch.manual_seed(seed)
    net = IVIMOptim()
    opt = torch.optim.Adam(net.parameters(),lr=CONFIG["lr"])
    tag = f"optim_s{seed}"
    run = dict(model="optim",seed=seed,metadata=meta)
    path = output/(tag+".json")
    pt = output/(tag+".pt")
    if path.exists():
        rec = read(path)
        require(rec["run"]==run and sha256(pt)==rec["checkpoint_sha256"],"Stale model")
        print(tag,"verified",flush=True)
        return
    history, best = [], None
    start = time.monotonic()
    for ep in range(1, CONFIG["cap"]+1):
        net.train()
        for _ in range(CONFIG["steps"]):
            batch = x[torch.randint(len(x),(CONFIG["batch"],))]
            opt.zero_grad(set_to_none=True)
            loss = (net.signal(batch)-batch).square().mean()
            loss.backward()
            opt.step()
        score = validate(net,val)
        require(math.isfinite(score),"Nonfinite validation score")
        history.append(dict(epoch=ep,score=score))
        if best is None or score<best["score"]:
            best = dict(epoch=ep,score=score,weights={k:v.detach().clone() for k,v in net.state_dict().items()})
        if ep==1 or ep%10==0:
            print(tag, ep, "validation",score,"best",best["epoch"],"elapsed",round(time.monotonic()-start),flush=True)
        if ep-best["epoch"]>=CONFIG["patience"]:
            break
    net.load_state_dict(best["weights"])
    require(validate(net,val)==best["score"],"Changed validation score")
    tmp = pt.with_suffix(".writing")
    torch.save(best["weights"], tmp)
    tmp.replace(pt)
    save_json(path,dict(run=run,history=history,best_epoch=best["epoch"],best_score=best["score"],
                        checkpoint_sha256=sha256(pt), parameters=sum(p.numel() for p in net.parameters())))
    print("Completed",tag,"best",best["epoch"],"of",ep,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=BASE)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    x,val,meta=samples()
    print("Curves",len(x),len(val),flush=True)
    for seed in SEEDS:
        train_seed(x,val,meta,seed,args.output)
