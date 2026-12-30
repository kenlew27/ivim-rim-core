# Independent verification

Run these commands from the repository root with `PIA_DATA_DIR` pointing to the challenge data. Set `PIA_AVG_S0` as described in the [main guide](../README.md). These commands use the original checkpoints, the locally supplied mean tissue baseline signal, the same 200 test cases and the original noise schedule. Keep generated files private. Some audit steps require historical outputs that are not included here. The full fitting jobs can take hours. Use a consistent environment when resuming.

```powershell
$env:OMP_NUM_THREADS = '3'
$env:MKL_NUM_THREADS = '3'
$env:OPENBLAS_NUM_THREADS = '1'
$folder = 'runs/overnight_checks'
New-Item -ItemType Directory -Path $folder -Force | Out-Null
python src/characterize_challenge_noise.py --out "$folder/noise_224.json"
python src/evaluate_comprehensive.py --device cpu --skip-ivim-net --skip-nlls --output "$folder/network.json"
Copy-Item -LiteralPath "$folder/network.json" -Destination "$folder/evaluation_detailed.json"
python src/evaluate_nlls_parallel.py --workers 8 --results-dir $folder
python src/check_benchmark_bounds.py --workers 5
python src/check_tumor_bounds.py --workers 3
python src/audit_replay.py
python src/ood_evaluation.py --device cpu --workers 8 --results-dir $folder
python src/audit_shifts.py
```

## Inputs and checks

The independent run used Windows, Python 3.12.10, PyTorch 2.11.0+cu128, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2 and tqdm 4.70.1. Network inference for this control ran on CPU. The original benchmark output files were retained.

- The primary CPU replay runs the frozen models at 12 noise levels and the standard NLLS implementation at four. The archived network file lacks explicit case IDs. The checker compares every 12-value error profile with all 200 profiles from the labeled replay. This supports the documented ascending order without recovering the missing metadata.
- The exploratory fit intersects the existing NLLS ranges with the Stage 1 bounds. This keeps D* above Dt. The solver, tolerances, segmented initialization and fallback rule are unchanged, with initial values clipped to the new intervals. Independent voxel fits allow air to be skipped without changing tissue predictions. `check_nlls_bounds.py` implements this fit. `check_benchmark_bounds.py` runs all four SNRs, reusing completed files only when inputs match. A partial file is a progress record.
- `check_tumor_bounds.py` refits the 9,040 tumor voxels for the original and three synthetic phenotypes, verifying unshifted scores against the full slices. The background shift leaves tumor signal unchanged. The script also counts non-tumor voxels below the NLLS lower limit for D*.
- `audit_replay.py` checks identities, input hashes, cohort sizes, composite arithmetic, paired tests and per-case differences. `replication.json` is the calculated control report.  Small floating-point and optimizer differences can affect scores. An identical sequence of case IDs and matching noise are essential.
- The CPU rerun of the original tissue shifts reads the CPU benchmark pair. It checks unshifted parity before writing its separate results file. `audit_shifts.py` recomputes all 72 paired tests, checks each composite against the individual parameter errors and reports changes in decisions and case counts in `shift_audit.json`.

## Initialization and implementation check

Run `python src/check_refiner_parity.py` from the repository root. For each encoder the CPU check sets seed 42 before constructing Stage 1, then runs the refiner with γ = 5 using both the original training path and the implementation that caches Stage 1 maps. Both use cases 0001–0020 for 20 Adam steps and 0601–0620 for validation. Temporary weights are discarded. The script compares the initial and final weights by tensor digests and the 20 individual validation scores numerically.

The measured check also compares initialization digests with the CUDA training manifest. The two CPU implementations matched exactly over these 20 steps. This does not establish equivalence over 200 epochs on a GPU. Resetting the seed immediately before creating the refiner changed the starting weights for both encoders.

## Exploratory seed-42 diagnostic

Once the eight seed-42 retrainings and the CPU replay are complete, run these two commands.

```powershell
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
python src/replay_seed42.py
python src/audit_shifts.py --seed42
```

The first command applies 12 models to each case and condition, including unrefined encoders, archived pipelines and the two original-order controls. Each of the 12,000 records in `runs/gamma_five/seed42_review/cpu_shift_cases.csv` identifies the case, condition, encoder and run. The second command verifies the scores and generates `runs/overnight_checks/shift_audit_seed42.json`. It records CPU versus training-device discrepancies for the eight retrained models. It does not treat a second inference pass as another training seed. Table B, panels D–E, in S1 Appendix uses this check. The larger five-seed experiment was incomplete.

## Interpretation

The bound comparisons are descriptive. The original tests used the primary NLLS bounds and Bonferroni thresholds of 0.05/16 for the benchmarks and 0.05/72 for the four shifts. Table F in S1 Appendix reports means and SDs across cases in the CPU replay. The archived sweep and the initialization controls share one seed. They cannot estimate between-seed variation.
