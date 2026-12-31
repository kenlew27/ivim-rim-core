# Independent smoothing experiment

This experiment asks whether spatial averaging alone can lower voxel error while making a regional difference less accurate. All inputs are generated analytically. It does not evaluate the neural networks, reconstruct the challenge images, or estimate clinical performance. We chose the design after the original study and fixed the settings before running this exploratory experiment.

## Run on CPU

Use a clean Python 3.12 environment. Run the following from the directory containing synthetic.py. No GPU, model files, challenge arrays, manuscript or authentication are required.

```text
python -m pip install --only-binary=:all: -r requirements-cpu.txt
python verify.py --out generated
```

The output directory must be new or empty. Omit the output option to test in temporary storage. The driver runs numerical controls, generates every map, and recomputes summaries from the resulting rows. It compares the counts and rounded means to the independent reference in verify.py. In the journal archive it also checks the unrounded rows against the two supplied CSVs. Each reported row is compared at relative tolerance 1e-9 and absolute tolerance 1e-10. The six settings use equal weights for maps. Neither the standard check nor the GitHub workflow loads trained models or uses study measurements.

If you have local copies of Manuscript.docx and S1_Appendix.pdf, give their folder to the following command.

```text
python verify.py --paper PATH_TO_FILES
```

This additional check compares Table N with the regenerated experiment. It also compares Table 2 with S1 Table J, checks consistency of the mean changes with printed before and after means, checks S1 Table B rankings and the initialization comparison, recalculates Wilson limits and conservative bounds, and checks the paired frequencies against the abstract and recurrence table. It uses the page layout of the submitted edition. A revised PDF may require changes to the parser. It cannot establish the validity of an underlying observation or recreate a model prediction, bootstrap interval or signed rank test from aggregate data.

## Design and measurements

On a 31 by 31 grid use a disk of radius 9, an ellipse with semiaxes 12 and 6 and the union of two disks of radius 7 centered at (−5,0) and (5,0). Include boundary pixels. A rim voxel has Euclidean distance at most 1 or 3 pixels to the nearest exterior pixel center. The rest form the core. Use a known baseline of 1, perfusion fraction 0.18 and tissue diffusivity 0.0012 mm²/s. Pseudodiffusivity is 0.024 mm²/s plus half the gap in the rim and minus half the gap in the core. Gaps are 0.006, 0.018 and 0.030 mm²/s.

Evaluate the biexponential signal at 12, 25, 45, 75, 120, 180, 270, 420, 600, 850 and 1050 s/mm². Add independent Gaussian noise with SD 1/SNR to both channels of the complex signal and take the magnitude. Use SNR 30 and 60. For each geometry use NumPy PCG64 with SeedSequence([817263, index]), indexing the three shapes above from zero. Draw a 32 by 2 by voxel by 11 standard normal array per geometry. Reuse each draw across widths, gaps and noise scales. Comparisons are paired and descriptive. The 1,152 maps share shapes and draws.

Minimize unweighted squared residuals separately per voxel. Grid values for tissue diffusivity run from 0.0006 to 0.0018 by 0.0001 and for pseudodiffusivity from 0.004 to 0.052 by 0.001 mm²/s. For each grid point project the observed signal minus the slow exponential onto the fast minus slow exponential. Clip the resulting fraction to [0.04, 0.40]. Keep the first minimum in ascending tissue diffusivity then ascending pseudodiffusivity order. The true parameters lie on the grid. There is no learning step.

Apply a Gaussian kernel with SD 1 pixel, truncated at four SDs, to each fitted pseudodiffusivity map. Divide the filtered masked values by the filtered mask weights. Use either the full mask or each true region separately. The second filter has access to the true boundary, which makes it a diagnostic control. Normalization can change regional means even within one region. No filter averages across draws.

## Data dictionary

* synthetic_maps.csv has two rows per fit, one per smoothing rule. The unique key is geometry, width, gap, snr, draw and smoothing. Rim and core give voxel counts. Draw numbers start at 1. Whole means averaging across the tumor. Separate uses the true boundary.
* Voxel is the root mean square of relative errors over the tumor. Absolute is the magnitude of the error in the estimated rim mean minus core mean. Gap and absolute use 0.001 mm²/s. Percent equals 100 times absolute divided by gap. Before refers to the unfiltered fit. After refers to the same fit after smoothing. Both is 1 only if voxel error fell and absolute contrast error rose. Ties are excluded.
* synthetic_summary.csv has 12 rows, one per SNR, gap and smoothing rule. Each summarizes 192 maps. Both is a count. Changes are mean after minus mean before. Changes in percentage error are in percentage points.

All numbers in the two generated files come from this experiment. Data from the original neural network study are outside this workflow.
