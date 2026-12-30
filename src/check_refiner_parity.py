"""Test initialization and short-run parity between the two Stage 2 implementations.

Runs both CPU paths on training cases 0001–0020 and validation cases 0601–0620.
Uses a temporary checkpoint directory. No test-set access or model selection for
the manuscript. This engineering check does not measure training variability.
"""
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import gamma_sensitivity as cached
import train_refiner as online
from evaluation_protocol import ROOT, DATA_DIR, save_json
from gamma_multiseed import initialize, init_digest
from summarize_gamma import require, read, sha256

STAGE1 = {"cnn": "pia_cnn_best.pt", "mlp": "pia_baseline.pt"}


def quick_cases(start, stop):
    # The online --quick option processes the first 20 cases in each split.
    return {(1, 601): range(1, 21), (601, 801): range(601, 621), (801, 1001): ()}[start, stop]


def run_online(model, temp):
    stage1 = STAGE1[model]
    shutil.copyfile(ROOT / "checkpoints" / stage1, temp / stage1)
    scores = []
    digest = []
    original_score = online.rRMSE_per_case

    class Traced(online.UNetRefiner):
        def __init__(self):
            super().__init__()
            digest.append(init_digest(self.state_dict()))

    def score(*args):
        y = original_score(*args)
        scores.append(float(y[0]))
        return y

    args = ["train_refiner.py", "--stage1", model, "--epochs", "1", "--quick",
            "--seed", "42", "--tumor_weight", "5"]
    with (patch.object(online, "run_dir", return_value=temp),
          patch.object(online, "UNetRefiner", Traced), patch.object(online, "rRMSE_per_case", score),
          patch.object(sys, "argv", args), patch.object(torch.cuda, "is_available", return_value=False)):
        online.main()
    require(len(scores) == 20 and len(digest) == 1, "Unexpected online training trace")
    state = torch.load(temp / f"refiner_{model}_e2e_best.pt", map_location="cpu", weights_only=True)
    return digest[0], init_digest(state), np.asarray(scores)


def check(model, manifest):
    with TemporaryDirectory(prefix="IVIM parity ") as tmp:
        first, last, values = run_online(model, Path(tmp))
    encoder, _ = cached.load_encoder(model, "cpu")
    with patch.object(cached, "range", quick_cases, create=True):
        train, val, test = cached.cache_inputs(encoder, model, DATA_DIR, "cpu")
    require(len(train) == len(val) == 20 and not test, "Wrong case subset")
    paired = init_digest(initialize(model, 42, "paired", "cpu").state_dict())
    refiner = initialize(model, 42, "original_order", "cpu")
    initial = init_digest(refiner.state_dict())
    require(first == initial and paired != first, "Unexpected initial states")
    if manifest:
        hashes = manifest["initialization"][model]
        require(first == hashes["original_order"] and paired == hashes["paired"]["42"],
                "Initial weights differ from the seed-42 runs")
    weights = [torch.from_numpy((body + 4. * tumor)[None, None]).float()
               for _, _, body, tumor in train]
    optimizer = torch.optim.Adam(refiner.parameters(), lr=1e-4)
    cached.train_epoch(refiner, optimizer, train, weights)
    require(all(int(v["step"]) == 20 for v in optimizer.state.values()), "Wrong Adam step count")
    final = init_digest(refiner.state_dict())
    v = np.asarray([r["composite_total"] for r in cached.evaluate(refiner, val)])
    gap = float(np.max(np.abs(v - values)))
    require(last == final and gap < 1e-12, "Different updates or validation results")
    return dict(online_initial=first, cached_initial=initial, paired_initial=paired,
                online_after_20=last, cached_after_20=final, max_validation_gap=gap,
                encoder_sha256=sha256(ROOT / "checkpoints" / STAGE1[model]))


if __name__ == "__main__":
    torch.set_num_threads(3)
    path = ROOT / "runs" / "gamma_five" / "manifest.json"
    manifest = read(path) if path.exists() else None
    results = {model: check(model, manifest) for model in STAGE1}
    output = dict(device="cpu", torch=str(torch.__version__), numpy=str(np.__version__),
                  scope="short implementation check only", gamma=5, seed=42, epochs=1,
                  training_cases=[1, 20], validation_cases=[601, 620], adam_steps=20, results=results,
                  training_run_id=manifest["run_id"] if manifest else None,
                  source_sha256={n:sha256(ROOT / "src" / n) for n in
                                 ("check_refiner_parity.py", "train_refiner.py", "gamma_multiseed.py",
                                  "gamma_sensitivity.py", "PIA.py", "utils.py")})
    save_json(ROOT / "runs" / "overnight_checks" / "refiner_parity.json", output)
    print("Both original-order initializations, updates and validation scores verified.")
