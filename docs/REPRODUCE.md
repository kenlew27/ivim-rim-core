# Reproducing the analysis in an authorized environment

Run commands from the project root in a private working copy. Use Python 3.12 and the packages in [requirements.txt](../requirements.txt). The CPU verification used Windows and PyTorch 2.11.0. CUDA training requires an appropriate PyTorch build. Store data outside version control. Use only trusted local files. Some training and audit scripts write caches, output tables, fitted weights and per-slice values.

## Inputs and calibration

Point `PIA_DATA_DIR` to a directory containing the original four-digit case filenames. The partitions are slices 0001–0600 for training, 0601–0800 for validation and 0801–1000 for internal testing. These are slice-level partitions. Source-volume identifiers were unavailable, so related anatomy across partitions cannot be ruled out.

The controlled-noise protocol uses the mean non-air baseline signal in the training partition, rounded to six decimal places. Compute it locally using the following PowerShell example with the actual authorized data path.

```powershell
$env:PIA_DATA_DIR = "D:\private\training-release"
$env:PIA_AVG_S0 = python src/evaluation_protocol.py
if ($LASTEXITCODE -ne 0) { throw "Check the training release" }
```

Alternatively, set `PIA_AVG_S0` to the calibration reported in the study's noise model. Do not estimate it from the validation or internal test slices. The paired script also accepts `--avg-s0`. Keep the same calibration for all controlled-noise runs.

## Paired replay

The paired analysis needs the test partition's `_gtDWIs.npy`, `_IVIMParam.npy` and `_TissueType.npy` arrays and the local calibration. Four original checkpoint files are required for exact replay. The recorded SHA-256 identifiers in [paired_ivim.py](../paired_ivim.py) distinguish these files from refits.

| Encoder | Stage 1 | Frozen-encoder refiner |
| --- | --- | --- |
| CNN | `pia_cnn_best.pt` | `refiner_cnn_e2e_best.pt` |
| MLP | `pia_baseline.pt` | `refiner_mlp_e2e_best.pt` |

The historical filename suffix “e2e” does not describe how the refiner was trained. Each encoder was frozen.

```powershell
python paired_ivim.py --data "$env:PIA_DATA_DIR" --checkpoints "D:\private\original-weights" --threads 5
```

This CPU command reports aggregate JSON. For each encoder the analysis pairs the same anatomy and noise before and after refinement. A discrepancy requires lower tumor D* relative RMSE and higher absolute error in recovering the reference rim-minus-core difference on the same slice. Additional checks use RMSE in physical units or require at least ten pixels in both regions. The Wilson intervals assume independent slices. Conservative bounds allow up to three slices per independent volume. Bootstrap intervals use 10,000 whole-slice resamples.

## Training and sensitivity

Use a fresh working copy for refits. The scripts write to `checkpoints/` and may resume existing training states. Keep original checkpoints in a different directory. Training requires the supplied noisy k-space arrays along with the labels and parameter references.

```powershell
python src/train_pia_mlp.py --seed 42
python src/train_pia_cnn.py --seed 42
python src/train_refiner.py --stage1 mlp --tumor_weight 5 --seed 42
python src/train_refiner.py --stage1 cnn --tumor_weight 5 --seed 42
python paired_ivim.py --data "$env:PIA_DATA_DIR" --refit
```

The last command skips the original checkpoint identity check for your own local training outputs and labels the result as an independent refit. Keep it separate from exact replay.

The secondary scripts use the four local files in `checkpoints/`. The following commands evaluate the reference fits and run the matched sensitivity protocol. Use `--device cpu` instead of CUDA on a CPU-only system for the final command.

```powershell
python src/gamma_sensitivity.py --stage1 cnn --seed 42 --gammas 2 5 10
python src/gamma_sensitivity.py --stage1 mlp --seed 42 --gammas 2 5 10
python src/gamma_multiseed.py --device cuda --stop-after-seed42
```

The last command limits training to eight fits. In each encoder, the paired settings reset the seed immediately before refiner construction at γ = 2, 5 and 10. The fourth fit at γ = 5 sets the seed before constructing Stage 1. That changes the random draws used to initialize Stage 2. The original checkpoints are separate controls. There is no estimate of variation over seeds from this matched subset.

The manifest records the full planned experiment. Removing the stop flag continues the larger plan if the inputs, source hashes, device and environment still match. The full-plan summary expects all runs. Refits cannot reconstruct an earlier training history just from a nominal seed. Use fresh output directories for new software versions and preserve the original manifests separately.

## Benchmark

Use the environment settings above and four model files in `checkpoints/`. With original weights, work in a separate copy from retraining. Fit the network and nonlinear least-squares baselines before running the shift comparison.

```powershell
python src/evaluate_comprehensive.py --device cpu --skip-ivim-net --skip-nlls
python src/evaluate_nlls_parallel.py --workers 4
python src/ood_evaluation.py --device cpu --workers 4
```

See the [CPU protocol](REPLAY.md) for additional checks and [comparator protocol](COMPARATORS.md) for separately trained controls. Some verification commands compare to private archived files or manifests and require those files in their recorded directory layout. The standalone utility module and calibration changes alter historical source digests. A new run must generate its own manifests.

## Statistics and figures

- `python signed_rank.py STUDY_ROOT OUTPUT_DIR` reconstructs the 104 signed-rank comparisons and writes `paired_tests.csv` to the chosen directory. It requires `results/evaluation_detailed.json`, `results/nlls_subset_results.json`, `results/ood_evaluation.json`, `runs/overnight_checks/network.json` and the paired CSVs, evaluation metadata and summary under `runs/direct_comparison/`. The three Bonferroni families contain 16, 72 and 16 comparisons.
- `python paired_analysis.py INPUT_DIR OUTPUT_DIR` uses `noise_cases.csv`, `supplied_cases.csv` and `cpu_shift_cases.csv` in one private directory. The first two come from the comparator analyses. The third comes from the seed-42 shift replay. Keep the outputs private. Run Python with assertions enabled.
- `python plot_figures.py --results RESULTS_DIR --summaries PRIVATE_JSON --out OUTPUT_DIR` draws Figs 1–6 and S1 Figs B and E. The results directory contains the three benchmark JSON files listed above. Omit both input flags to draw just the method schematic and worked example.

For the private JSON file, provide three keys with the rounded quantities in S1. The ordering below is required. This file stays outside the public repository.

| Key | Structure |
| --- | --- |
| `counts` | Three rows for relative RMSE, physical RMSE and relative RMSE with the region-size filter. Each row contains CNN then MLP pairs of numerator and denominator from Table I, panels E–G. |
| `bias` | Four rows for rim before, rim after, core before and core after. Each row contains CNN then MLP pairs of mean and SD in units of 10⁻³ mm²/s from Table I, panel J. |
| `gamma` | Two rows for CNN then MLP. Each row contains an array of three earlier sweep means, an array of three repeated sweep means, the original-order check and the original checkpoint. Use total test means at weights 2, 5 and 10 from Table B. |

Typography and rendering can vary by platform. The figure reference environment used Arial. Numeric checks are more portable than image hashes.
