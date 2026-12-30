# Independent comparator protocol

This additional analysis was specified after reviewing the primary experiments, before evaluating the new networks on the test set. It is exploratory. The original models, their four benchmark settings and the two original statistical families stay fixed. There is no clinical validation.

## Question and controls

Can direct supervision achieve similar parameter accuracy without a frozen encoder? Does the label-free stage outperform an established alternative when it is fit to this protocol? Apply three self-contained CPU controls using the same 600 training, 200 validation and 200 internal test slices.

* **Direct U-Net** predicts f, Dt and D* simultaneously from eight normalized magnitude images. It has two average-pooling levels, skip concatenations, nearest-neighbor upsampling and two 3 × 3 convolutions at each of 16, 32, 64, 32 and 16 channels. A 1 × 1 convolution predicts the maps.
* **Direct voxelwise MLP** uses the same signals at one voxel and three hidden layers of 64 units. It provides a nonspatial supervised control. It differs in capacity as well as spatial context.
* **Adapted IVIM-NEToptim** implements the parallel architecture and optimization settings described by [Kaandorp et al., Table 1 and Section 2](https://onlinelibrary.wiley.com/doi/10.1002/mrm.28852). Four independent branches predict f, Dt, D* and a normalized baseline amplitude. Each has two hidden layers of eight units with batch normalization, ELU, and 10% dropout after the first hidden layer. Sigmoid outputs use the study's Stage 1 ranges and an amplitude range of 0.52–1.48. We adapted the intervals, eight b-values, held-out training design and validation sampling to this dataset. This is a new implementation with new weights. Never use the unverified historical ivim_net entry as the new result.

The two direct models use leaky ReLU (negative slope 0.1), a linear prediction layer and normalized training targets. Divide by the measured b = 0 signal (floor 10⁻⁸), clip ratios to [0, 2], subtract 0.6 and multiply by 2. Clip estimated parameters to the Stage 1 intervals at inference. Use the same supervised objective as Stage 2 (γ = 5), with zero air weight, 40 passes, one Adam update per slice and a cosine schedule from 0.001 to 0.00002. Pair the shuffled order by seed between direct models. Select the earliest minimum validation mean total composite error at even epochs. These are independently trained controls with different training budgets and capacities from the original networks.

IVIM-NEToptim uses untruncated normalized signals and minimizes reconstruction MSE. Draw 500 random batches of 128 non-air curves with replacement per epoch, Adam learning rate 0.00003. Validate on 128 fixed randomly sampled non-air curves per validation slice. Select the first minimum validation reconstruction MSE, with patience 10 epochs and a maximum of 200. Parameter labels, tumor identity and test inputs play no role in this fit. All methods use the full slice without masks at inference.

## Analysis fixed before test evaluation

As a separate descriptive check, reconstruct all 200 held-out noisy k-space files directly using the orthonormal inverse Fourier transform and magnitude. Add no noise. Compare the original and restricted NLLS fits, the four archived models and all 15 control fits. Report total and tumor composite errors and individual tumor parameters. This is the supplied challenge training-set noise on a held-out internal partition. It is distinct from both the controlled sweep and the official test set. Do not add a fourth hypothesis family.

Use seeds 42, 123, 456, 789 and 2026 for each new method. Select every fit by validation alone. Use the exact controlled noise and case IDs from the CPU replay, all 12 noise levels and all four synthetic shifts at SNR 20. Compare the fixed original pipelines with the arithmetic mean of the five scalar errors for each test case. No ensemble of prediction maps is used. Report the SD of the five run means separately from uncertainty across 200 cases. The comparisons condition on the available fits. The five training starts are not separate cases and do not count toward the independent γ study.

At SNRs 50, 20, 10 and 5 compare total composite rRMSE for (i) direct U-Net vs refined CNN, (ii) direct MLP vs refined MLP, (iii) adapted IVIM-NEToptim vs CNN-PIA and (iv) adapted IVIM-NEToptim vs MLP-PIA. The new family has 16 two-sided paired Wilcoxon tests with Bonferroni correction. Differences are comparator minus original. Compute descriptive pointwise 95% percentile intervals of paired mean differences using 10,000 case resamples, keeping all seeds for each selected case together. Report how many individual run means favor each method. Shift, regional, additional noise levels and rim–core comparisons are descriptive. No model or hyperparameter selection is permitted on these outcomes.

### Repeated noise at the primary test level

Added while training the controls, before their test results were available. Repeat the SNR 20 evaluation of all seven network methods with four additional independent noise draws per phantom. Use NumPy RandomState with seed 10000 × case + 7 + 100 × j for j = 0–4. The first draw reproduces the controlled test. Validate it against the existing case scores. Use identical noise across methods and starts within each case and draw. Report the five 200-case means for both total and tumor error, averaging comparator starts within a case. These paired repeats are descriptive. They do not create 1000 independent subjects or new training seeds. NLLS remains in the original, bounds and supplied-noise analyses.

## Running the analyses

Use the repository root, the Python environment in [the replay instructions](REPLAY.md), and the original four network checkpoints. Set `PIA_DATA_DIR` to the challenge array directory. In addition to the original protocol, retain the supplied noisy k-space arrays for 0801–1000. The analysis checks the experiment identity in `runs/gamma_five/manifest.json` and the [independent CPU replay](REPLAY.md) in `runs/overnight_checks`. The gamma training results do not enter any comparator mean. Archival verification checks the exact local CPU replay hashes. A different hardware, software or checkpoint build can change floating-point results and requires a separate provenance record.

The following PowerShell sequence runs the controls without concurrent training. Check the exit code after each command. A successful rerun validates existing training records and resumes unfinished work where checkpoints exist. The temporary cache holds training and validation arrays and must remain local.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "4"
$env:OMP_NUM_THREADS = "4"
$cache = Join-Path $env:TEMP "ivim_direct_inputs"
python -u src/train_direct.py --cache $cache --threads 4
python -u src/ivim_optim_control.py
python -u src/evaluate_controls.py --threads 3
python -u src/summarize_controls.py
python -u src/supplied_networks.py --model primary --threads 2
python -u src/supplied_networks.py --model optim unet voxel --threads 3
python -u src/repeat_noise.py --threads 3
python -u src/summarize_noise.py
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -u src/supplied_nlls.py --workers 5
python -u src/supplied_networks.py --summarize

```

The reported supervised fits used three processes with four threads each. `--worker 0`, `--worker 1` and `--worker 2` partition the same ten fits. Prepare the cache once before concurrent access. The self-supervised control runs in a single thread. Model selection, test scores, case identifiers, checkpoints and hashes stay in `runs/direct_comparison`. The per-case files store scalar errors, with gamma fits kept under `runs/gamma_five`.
