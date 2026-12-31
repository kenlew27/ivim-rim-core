# Voxel error and rim–core contrast in simulated breast diffusion MRI

Ken Lew and Batuhan Gundogdu

This repository contains the analysis and training code for a simulation study of intravoxel incoherent motion (IVIM) MRI. It asks whether improving voxel accuracy also improves the estimated difference between a tumor's rim and core. It evaluates a multilayer perceptron and a convolutional encoder, each paired with a spatial refiner. Clinical performance was outside the scope of this study.

## Verify the independent experiment on CPU

Run from the repository root in a clean Python 3.12 environment.

~~~text
python -m pip install --only-binary=:all: -r requirements-cpu.txt
python verify.py --out generated
~~~

This recreates S1 Table N from analytical IVIM signals, bounded least squares and two smoothing rules. It checks 1,152 fitted maps and 2,304 paired comparisons. No training, study data, cloud services or weights are involved. Omit the output option for a temporary run. [Protocol and column definitions](docs/INDEPENDENT.md).

With local copies of Manuscript.docx and S1_Appendix.pdf, use `python verify.py --paper PATH_TO_FILES` to also check printed summaries. GitHub Actions uses only the independent experiment. To run every local test including neural interfaces, install requirements.txt and use `python verify.py --full`.

## Try the idea without study data

With Python 3.12, run the following command from the repository root. It uses only the standard library.

```text
python demo.py
```

The example assigns constant values to two regions of a square. It shows how correcting a core estimate can reduce voxel error while a larger rim underestimate distorts the difference between regions. All inputs are chosen for this illustration. The example reproduces the calculation in S1 Fig E.

To test the model interfaces, fitting, noise schedule and paired metrics, install the dependencies into a clean environment.

```text
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python plot_figures.py
```

With no study files, the figure script draws the model workflow, architecture diagrams and the two-region example. The tests construct their own inputs and initialize the networks locally. No test downloads data or requires a GPU.

## Data and permissions

The study used the **training release** of the [2024 AAPM IVIM-dMRI Reconstruction Challenge](https://www.aapm.org/GrandChallenge/IVIM-dMRI/Default.asp). We used internal partitions of that release. The official competition test set is unnecessary.

Consult the provider about eligibility, registration and access to the training release. The listed contacts are Xun Jia (xunjia@jhu.edu) and AAPM (emily@aapm.org). Availability to new applicants is unconfirmed. The challenge terms restrict use to noncommercial scientific studies and prohibit redistribution of downloaded code, datasets and derived data outside registered teams.

This source release excludes challenge files, images, case-level measurements, study figures, fitted weights and the training-derived signal calibration. The included reader, error metrics and nonlinear fit in `src/utils.py` are standalone implementations. The [software license](LICENSE) grants no rights to the challenge material or fitted weights.

**Keep study inputs and outputs private.** Use a private working directory. Do not attach images, scores, weights or generated files to GitHub issues, pull requests, releases or public logs. The ignore file is a convenience and cannot prevent intentional staging.

## Reproduce the analyses

See the [result and file guide](docs/REPRODUCE.md#result-guide). The public scripts for S1 Tables I and J take the original calibration from an authorized local source. The results of those analyses cannot be inferred from the generated example.

| Goal | Requirements | Entry point |
| --- | --- | --- |
| Check the mathematical example and model interfaces | Python and generated inputs | `demo.py` and `tests/` |
| Repeat the original paired D* analysis | Authorized inputs, calibration and four original checkpoints | [Paired replay](docs/REPRODUCE.md#paired-replay) |
| Train new models and test sensitivity to tumor weight γ | Full authorized release and compute for training | [Training and sensitivity](docs/REPRODUCE.md#training-and-sensitivity) |
| Run the controlled-noise benchmark and shift experiments | Local data and trusted models | [Benchmark](docs/REPRODUCE.md#benchmark) and [CPU checks](docs/REPLAY.md) |
| Fit direct and self-supervised comparators | Benchmark, local training inputs and run manifests | [Comparator protocol](docs/COMPARATORS.md) |
| Verify paired tests or regenerate figures | Privately held study outputs or local summaries | [Statistics and figures](docs/REPRODUCE.md#statistics-and-figures) |

Exact replay depends on the original weights, whose redistribution rights remain unresolved. The paired script checks their identifiers before loading. A separate refit mode evaluates newly trained models. Training again can produce different estimates, even with the same seed. Only seed 42 completed the matched γ analysis for both encoders and the original-order γ = 5 controls. Five starts were used for the separate comparator experiments.

## Attribution

The simulation framework and acquisition benchmark are described in the [challenge report by Hu and colleagues](https://doi.org/10.1002/mp.17998), [Graff’s digital breast phantom](https://doi.org/10.1117/12.2216312) and the [VICTRE study by Badano and colleagues](https://doi.org/10.1001/jamanetworkopen.2018.5474). The MLP adapts the Chicago implementation (batuhan-gundogdu, PIA_IVIM, PIA.py, revision fa73ac7ab4926ae6ae8f11e10038d8935dc94f66). The method builds on the [PIA framework](https://github.com/batuhan-gundogdu/PIA_IVIM). The independent IVIM-NEToptim adaptation follows [Kaandorp and colleagues](https://doi.org/10.1002/mrm.28852).
