"""Paired Stage 2 gamma experiment. Rerun the same command to resume."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from evaluation_protocol import DATA_DIR, NOISE, ROOT, save_json
from gamma_sensitivity import (UNetRefiner, cache_inputs, evaluate, load_encoder,
                               summarize, train_epoch)

SEEDS = (42, 123, 456, 789, 2026)
GAMMAS = (2, 5, 10)
MODELS = ("cnn", "mlp")
EPOCHS = 200
LR = 1e-4
DEFAULT_OUTPUT = ROOT / "runs" / "gamma_five"


def plan():
    # Do both seed-42 comparisons early. Never pool the diagnostic with the sweep.
    for model in MODELS:
        yield model, 42, 5, "paired"
        yield model, 42, 5, "original_order"
    for seed in SEEDS:
        for model in MODELS:
            for gamma in GAMMAS:
                if (seed, gamma) != (42, 5):
                    yield model, seed, gamma, "paired"


def selected_plan(stop_after_seed42):
    for job in plan():
        if not stop_after_seed42 or job[1] == 42:
            yield job


def job_name(model, seed, gamma, order):
    return f"{model}_{order}_s{seed}_g{gamma}"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def data_digest(data):
    h = hashlib.sha256()
    for case in range(1, 1001):
        for key in ("IVIMParam", "TissueType", "NoisyDWIk" if case <= 800 else "gtDWIs"):
            p = data / f"{case:04d}_{key}.npy"
            h.update(p.name.encode())
            h.update(file_digest(p).encode())
    return h.hexdigest()


def init_digest(state):
    h = hashlib.sha256()
    for name, tensor in state.items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def initialize(model, seed, order, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    if order == "original_order":
        # train_refiner.py creates and loads the encoder before constructing Stage 2.
        encoder, _ = load_encoder(model, device)
    elif order != "paired":
        raise ValueError(order)
    return UNetRefiner().to(device)


def audit_initializations(device):
    results = {}
    for model in MODELS:
        paired = {}
        for seed in SEEDS:
            baseline = initialize(model, seed, "paired", device).state_dict()
            digest = init_digest(baseline)
            for _ in GAMMAS[1:]:
                if init_digest(initialize(model, seed, "paired", device).state_dict()) != digest:
                    raise RuntimeError("Unmatched starting weights")
            paired[str(seed)] = digest
            if seed == 42:
                original = initialize(model, seed, "original_order", device).state_dict()
                differences = [k for k in baseline if not torch.equal(original[k], baseline[k])]
                original_digest = init_digest(original)
        if len(set(paired.values())) != len(SEEDS) or original_digest in paired.values():
            raise RuntimeError("Unexpected identical initialization")
        results[model] = dict(paired=paired, original_order=original_digest,
                              n_tensors=len(baseline), changed_tensors=differences)
    return results


def save_state(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".writing")
    torch.save(obj, tmp)
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_model(net, val, test):
    output = {}
    for name, cache, first in (("validation", val, 601), ("test_snr20", test, 801)):
        rows = evaluate(net, cache)
        if len(rows) != 200 or not all(math.isfinite(v) for r in rows for v in r.values()):
            raise ValueError(f"Incomplete {name} evaluation")
        output[name] = summarize(rows)
        output[name + "_cases"] = [dict(case=first+i, **r) for i, r in enumerate(rows)]
    return output


def fit(job, inputs, manifest, run_id, out, resume, device, index):
    model, seed, gamma, order = job
    tag = job_name(*job)
    train, val, test = inputs
    net = initialize(model, seed, order, device)
    initial = init_digest(net.state_dict())
    hashes = manifest["initialization"][model]
    if initial != (hashes["paired"][str(seed)] if order == "paired" else hashes["original_order"]):
        raise RuntimeError("Initialization mismatch for " + tag)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    hist, best, starting_epoch = [], None, 0
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved["run_id"] != run_id:
            raise ValueError("Incompatible resume file. Use a separate run directory.")
        if saved["tag"] == tag:
            net.load_state_dict(saved["network"])
            opt.load_state_dict(saved["optimizer"])
            hist, best = saved["history"], saved["best"]
            starting_epoch = hist[-1]["epoch"]
        elif not (out / (saved["tag"] + ".json")).exists():
            raise ValueError("Unexpected pending job " + saved["tag"])
        del saved
    weights = [torch.from_numpy((b + (gamma - 1.0)*t)[None, None]).float().to(device)
               for _, _, b, t in train]
    start = time.monotonic()
    status = dict(run_id=run_id, job=tag, finished=index, total=32,
                  epoch=starting_epoch, epochs=EPOCHS, state="training")
    save_json(out / "progress.json", dict(status, updated=now()))
    print(now(), tag, f"starting after epoch {starting_epoch}", flush=True)
    for epoch in range(starting_epoch + 1, EPOCHS + 1):
        avg = train_epoch(net, opt, train, weights)
        if epoch % 5:
            continue
        value = float(np.mean([r["composite_total"] for r in evaluate(net, val)]))
        if not math.isfinite(value):
            raise RuntimeError("Invalid validation score")
        hist.append(dict(epoch=epoch, train_loss=avg, val_composite_total=value))
        if best is None or value < best["value"]:
            best = dict(epoch=epoch, value=value,
                        weights={k: x.detach().to("cpu", copy=True) for k, x in net.state_dict().items()})
        if epoch % 20 == 0 or epoch == 5:
            save_state(resume, dict(run_id=run_id, tag=tag, network=net.state_dict(),
                                    optimizer=opt.state_dict(), best=best, history=hist))
        speed = (time.monotonic() - start)/(epoch - starting_epoch)
        save_json(out / "progress.json", dict(status, updated=now(), epoch=epoch, seconds_per_epoch=speed,
                  best_epoch=best["epoch"], best_val=best["value"]))
        print(now(), tag, epoch, f"validation {value:.7f} best {best['epoch']} {speed:.2f}s/epoch", flush=True)
    net.load_state_dict(best["weights"])
    metrics = evaluate_model(net, val, test)
    if abs(metrics["validation"]["composite_total"]["mean"] - best["value"]) > 1e-6:
        raise ValueError("Best checkpoint failed validation replay for " + tag)
    checkpoint = out / "checkpoints" / (tag + ".pt")
    save_state(checkpoint, best["weights"])
    save_json(out / (tag + ".json"), dict(run_id=run_id, model=model, seed=seed, gamma=gamma,
              order=order, initial_sha256=initial, best_epoch=best["epoch"], history=hist,
              checkpoint_sha256=file_digest(checkpoint), completed=now(), **metrics))
    print(now(), tag, "completed", index+1, "/ 32", flush=True)


def run(args):
    out, device = args.output, args.device
    print(now(), "Verifying data, checkpoints and initialization", flush=True)
    sources = ["gamma_multiseed.py", "gamma_sensitivity.py", "PIA.py", "utils.py", "evaluation_protocol.py"]
    files = [ROOT / "src" / s for s in sources] + [ROOT / "checkpoints" / f for f in
             ("pia_cnn_best.pt", "pia_baseline.pt", "refiner_cnn_e2e_best.pt", "refiner_mlp_e2e_best.pt")]
    manifest = dict(seeds=list(SEEDS), gammas=list(GAMMAS), epochs=EPOCHS, lr=LR, optimizer="Adam",
                    batch_size=1, selection="minimum validation composite_total every 5 epochs",
                    split=[[1, 600], [601, 800], [801, 1000]], test_sigma=0.05, noise=NOISE,
                    training_order="ascending", torch=str(torch.__version__), numpy=np.__version__,
                    device=device, gpu=torch.cuda.get_device_name() if device == "cuda" else None,
                    cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                    data_sha256=data_digest(args.data_dir),
                    sha256={s.name: file_digest(s) for s in files},
                    initialization=audit_initializations(device),
                    jobs=[job_name(*job) for job in plan()])
    run_id = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    manifest["run_id"] = run_id
    fp = out / "manifest.json"
    if fp.exists() and read(fp) != manifest:
        raise RuntimeError("Training inputs changed. Choose a fresh output directory.")
    save_json(fp, manifest)
    print(now(), "Manifest", run_id, flush=True)
    caches = {}
    for model in MODELS:
        encoder, released = load_encoder(model, device)
        caches[model] = cache_inputs(encoder, model, args.data_dir, device)
        ref = UNetRefiner().to(device)
        ref.load_state_dict(torch.load(released, map_location=device, weights_only=True))
        reference = evaluate_model(ref, *caches[model][1:])
        archived = read(ROOT / "results" / f"gamma_sensitivity_{model}.json")["runs"]["released_gamma5"]
        for split in ("validation", "test_snr20"):
            for key, entry in reference[split].items():
                if abs(entry["mean"] - archived[split][key]["mean"]) > 1e-4:
                    raise ValueError(f"Check released reference {model} {split} {key}: {entry}")
        save_json(out / f"{model}_reference.json", dict(model=model, run_id=run_id, **reference))
        print(now(), model, "released control", reference["test_snr20"]["composite_total"], flush=True)
        del encoder, ref
    jobs = list(selected_plan(args.stop_after_seed42))
    for index, job in enumerate(jobs):
        tag = job_name(*job)
        result = out / (tag + ".json")
        if result.exists():
            done = read(result)
            if done["run_id"] != run_id or done["checkpoint_sha256"] != file_digest(out / "checkpoints" / (tag+".pt")):
                raise ValueError("Mismatched job " + tag)
            print("Verified finished job", tag, flush=True)
            continue
        fit(job, caches[job[0]], manifest, run_id, out, args.resume, device, index)
    if args.stop_after_seed42:
        # Retain the full plan for later continuation. Never mark the other seeds as trained.
        progress = out / "progress.json"
        if not progress.exists() or read(progress).get("finished", 0) < len(jobs):
            save_json(progress, dict(run_id=run_id, state="seed42_complete",
                                     finished=len(jobs), total=len(manifest["jobs"]), updated=now()))
        print(now(), "Seed 42 fits and initialization checks complete", flush=True)
        return
    save_json(out / "progress.json", dict(run_id=run_id, state="trained", finished=32, total=32, updated=now()))
    print(now(), "All 32 training runs finished", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stop-after-seed42", action="store_true",
                   help="Run only the eight seed-42 fits and keep the full plan resumable.")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--resume", type=Path, help="Location of rolling checkpoint, preferably outside synced folders")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.resume = args.resume or args.output / "resume.pt"
    with (args.output / "run.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(args)
        except Exception as exc:
            print(now(), "FAILED", repr(exc), file=sys.stderr, flush=True)
            raise


if __name__ == "__main__":
    main()
