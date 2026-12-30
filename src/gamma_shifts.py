"""Exploratory replay of the 4 tissue shifts. No training, tuning, or checkpoint selection.

Use the manifest-verified matched runs and the two archived pipelines. Keep all
case means and the original-order diagnostic separate. The smoke test (--smoke)
checks the first two cases at seed 42 without saving any tables.
"""
import argparse
import csv
from pathlib import Path
from statistics import fmean, stdev

import numpy as np
import torch

from evaluation_protocol import CASES, DATA_DIR, ROOT, noise_components, save_json
from gamma_multiseed import data_digest
from gamma_sensitivity import UNetRefiner, denormalize_params, load_encoder, normalize_params
from ood_evaluation import (CONDITIONS, SIGMA, compute_case_metrics, compute_rim_core_masks,
                            forward_ivim_signal, make_condition_params)
from summarize_gamma import GAMMAS, METRICS, MODELS, SEEDS, read, require, sha256, summarize, verified_run

BASE = ROOT / "runs" / "gamma_five"
EXPECTED_CONDITIONS = ("id", "ood_necrotic", "ood_hypervascular", "ood_heterogeneous", "ood_background")
PARAMS = ("f", "Dt", "Dstar")
RECOVERY = tuple("recovery_" + p for p in PARAMS)


def summaries(rows):
    """Ratio for each heterogeneous lesion, then mean across cases."""
    result = {}
    for cond in CONDITIONS:
        subset = [r for r in rows if r["condition"] == cond]
        keys = METRICS + (RECOVERY if cond == "ood_heterogeneous" else ())
        result[cond] = {k: fmean(row[k] for row in subset) for k in keys}
    return result


def record_fields(x, baseline):
    tumor = "composite_tumor"
    hyper = x["ood_hypervascular"][tumor]
    background = x["ood_background"]
    het = x["ood_heterogeneous"]
    return dict(id=x["id"][tumor], necrotic=x["ood_necrotic"][tumor],
                hypervascular=hyper, heterogeneous=het[tumor], background=background[tumor],
                hyper_delta=hyper - baseline["ood_hypervascular"][tumor],
                tumor_delta=background[tumor] - x["id"][tumor],
                f_fold=background["f_nontumor"] / x["id"]["f_nontumor"],
                **{k: 100 * het[k] for k in RECOVERY})


def summarize_rows(rows, archive, baseline_cases):
    def summarize_subset(m, seed, gamma):
        subset = [r for r in rows if (r["encoder"],r["seed"],r["gamma"]) == (m,seed,gamma)]
        require([(r["case"],r["condition"]) for r in subset] ==
                [(c,k) for c in baseline_cases for k in CONDITIONS], "Missing or duplicated shift records")
        return summaries(subset)

    output = {}
    for model in MODELS:
        base = summarize_subset(model, "stage1", 0)
        ref = summarize_subset(model, "original", 5)
        if len(baseline_cases) == 200:
            for meth, x in ((model, base), (model+"_ref", ref)):
                for key in RECOVERY:
                    expected = archive["heterogeneous_rim_core"][meth][key[9:]]["contrast_recovery_ratio"]["mean"]
                    require(abs(x["ood_heterogeneous"][key]-expected) < 1e-4, "Archived contrast mismatch")
        by_run = []
        groups = {}
        for gamma in GAMMAS:
            values = []
            for seed in SEEDS if len(baseline_cases) == 200 else (42,):
                vals = record_fields(summarize_subset(model, seed, gamma), base)
                by_run.append(dict(seed=seed, gamma=gamma, **vals))
                values.append(vals)
            groups[str(gamma)] = {k: dict(mean=fmean(a[k] for a in values),
                    sd=stdev(a[k] for a in values) if len(values)>1 else None) for k in values[0]}
        output[model] = dict(stage1=record_fields(base,base), original=record_fields(ref,base),
                             runs=by_run, groups=groups)
    return output


def encode(encoder, model, noisy, device):
    ratio = noisy / np.clip(noisy[:, :, :1], 1e-8, None)
    if model == "cnn":
        inputs = torch.from_numpy(ratio.transpose(2,0,1)[None]).float().to(device)
        raw = encoder(inputs)
    else:
        inputs = torch.from_numpy(ratio.reshape(-1,8)).float().to(device)
        raw = [v.view(1,1,200,200) for v in encoder(inputs)[-3:]]
    return raw, normalize_params(*raw)


def archive_replay(raw, refiner, device):
    # ood_evaluation uses NumPy between stages. The gamma pipeline uses PyTorch.
    maps = [x[0,0].cpu().numpy() for x in raw]
    fields = [UNetRefiner.NORM[k] for k in PARAMS]
    a = np.stack([(x-d["min"])/d["range"] for x,d in zip(maps,fields)])
    out = refiner(torch.from_numpy(a).float().unsqueeze(0).to(device))[0].cpu().numpy()
    y = [np.clip(x*d["range"]+d["min"], 0., hi)
         for x,d,hi in zip(out,fields,(.45,.003,.07))]
    return maps, y


@torch.inference_mode()
def run(folder, data_dir, result, device, smoke=False):
    manifest = result["manifest"]
    require(list(EXPECTED_CONDITIONS) == CONDITIONS and SIGMA == 0.05, "Changed shift protocol")
    for name, h in manifest["sha256"].items():
        where = ROOT / ("src" if name.endswith(".py") else "checkpoints") / name
        require(sha256(where) == h, f"Training source or weight changed: {name}")
    if not smoke:
        require(data_digest(data_dir)==manifest["data_sha256"], "Input data differ from training manifest")
    archive = read(ROOT / "results" / "ood_evaluation.json")
    models, expected = {}, {}
    require(device == manifest["device"], "Use the training backend to verify per-case agreement")
    for m in MODELS:
        encoder, original = load_encoder(m, device)
        refiners = {}
        expected[m,"original",5] = read(folder / (m+"_reference.json"))["test_snr20_cases"]
        paths = {("original",5): original}
        for s in (42,) if smoke else SEEDS:
            for g in GAMMAS:
                name = f"{m}_paired_s{s}_g{g}"
                verified_run(folder, manifest, m, "paired", s, g)
                paths[s,g] = folder / "checkpoints" / (name+".pt")
                expected[m,s,g] = read(folder / (name+".json"))["test_snr20_cases"]
        for key, path in paths.items():
            net = UNetRefiner().to(device)
            net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            refiners[key] = net.eval()
        models[m] = encoder, refiners

    rows = []
    cases = CASES[:2] if smoke else CASES
    maxdiff = {"original":0.0, "stage1":0.0, "paired":0.0}
    for i, c in enumerate(cases):
        gt = np.abs(np.load(data_dir / f"{c:04d}_gtDWIs.npy")).astype(np.float64)
        tissue = np.load(data_dir / f"{c:04d}_TissueType.npy")
        params = np.load(data_dir / f"{c:04d}_IVIMParam.npy")
        tumor = tissue == 8
        rim, core = compute_rim_core_masks(tumor)
        re, im = noise_components(c, SIGMA, gt.shape)
        for cond in CONDITIONS:
            p = make_condition_params(params, tissue, cond)
            image = gt.copy()
            if cond == "ood_background":
                image = forward_ivim_signal(gt[:,:,:1],p)
                require(np.allclose(gt[tumor],image[tumor],atol=1e-12,rtol=0), "Background shift changed tumor")
            elif cond != "id":
                image[tumor] = forward_ivim_signal(gt[:,:,:1],p)[tumor]
            noisy = np.sqrt((image+re)**2 + im**2)
            truth = np.moveaxis(p,2,0)
            for m,(encoder, refiners) in models.items():
                raw, z = encode(encoder,m,noisy,device)
                unrefined, archived = archive_replay(raw,refiners["original",5],device)
                pred = {key:net(z) for key,net in refiners.items() if key[0]!="original" or cond=="id"}
                # Move each set of maps to the CPU in a single transfer.
                maps = torch.cat(denormalize_params(torch.cat(list(pred.values()))),dim=1).cpu().numpy()
                out = dict(zip(pred,maps))
                if cond == "id":
                    # Reevaluate the benchmark refiner also using the paired pipeline normalization.
                    ref = compute_case_metrics(*out["original",5], *truth, tissue)
                    prior = expected[m,"original",5][i]
                    require(max(abs(ref[k]-prior[k]) for k in METRICS)<1e-5, "Gamma reference case mismatch")
                out["stage1",0], out["original",5] = unrefined, archived
                for (seed,g), est in out.items():
                    scores = compute_case_metrics(*est, *truth, tissue)
                    row = dict(case=c, condition=cond, encoder=m, seed=seed, gamma=g,
                               **{k:float(scores[k]) for k in METRICS})
                    if cond == "ood_heterogeneous":
                        for k,y,v in zip(RECOVERY,est,truth):
                            row[k] = float((y[rim].mean()-y[core].mean())/(v[rim].mean()-v[core].mean()))
                    require(all(np.isfinite(row[k]) for k in METRICS + (RECOVERY if cond=="ood_heterogeneous" else ())),
                            f"Invalid values in {m} case {c}")
                    if isinstance(seed,str):
                        source = archive["conditions"][cond][m if seed=="stage1" else m+"_ref"]
                        gap = max(abs(row[k]-source[k]["per_patient"][i]) for k in METRICS)
                        maxdiff[seed] = max(maxdiff[seed],gap)
                    elif cond == "id":
                        source = expected[m,seed,g][i]
                        require(source["case"]==c, "Unexpected test case")
                        gap = max(abs(row[k]-source[k]) for k in METRICS)
                        maxdiff["paired"] = max(maxdiff["paired"],gap)
                    rows.append(row)
        if (i+1)%20==0 or smoke:
            print("Shift replay", i+1, "/", len(cases), maxdiff, flush=True)
    require(maxdiff["paired"] < 1e-5 and max(maxdiff.values()) < 1e-5, f"Case parity failed: {maxdiff}")
    models = summarize_rows(rows, archive, cases)
    if smoke:
        return
    require(len(rows)==200*5*(30+4), "Incomplete shift matrix")
    csvfile = folder / "shift_cases.csv"
    with csvfile.open("w",newline="",encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])+list(RECOVERY))
        w.writeheader()
        w.writerows(rows)
    report = dict(run_id=manifest["run_id"], n_cases=len(cases), models=models, device=device,
                  case_csv_sha256=sha256(csvfile), max_case_replay_difference=maxdiff,
                  sources={n:sha256(ROOT/"src"/n) for n in ("gamma_shifts.py","ood_evaluation.py")})
    save_json(folder / "shift_summary.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=BASE)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--device", choices=("cpu","cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    result = dict(manifest=read(a.folder/"manifest.json")) if a.smoke else summarize(a.folder)
    run(a.folder, a.data_dir, result, a.device, smoke=a.smoke)
