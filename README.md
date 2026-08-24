# Carinthia-S SEM Defect Segmentation

Normal-reference anomaly localization, frozen Segment Anything, and calibrated
GT-free test-time routing for binary SEM defect segmentation.

The project addresses a practical limitation of continuous anomaly heatmaps:
they localize suspicious pixels, but threshold choice leaves the final defect
extent ambiguous for area, diameter, component-count, centroid, and downstream
decision rules. The proposed pipeline retains the heatmap as evidence while
producing an explicit boundary-aware binary mask.

## Final report

- [Self-contained HTML report](reports/carinthia_s_final_report.html)
- [Report guide and metric provenance](reports/carinthia_s_final_report.md)
- [Machine-readable derived analysis](reports/carinthia_s_final_report.metrics.json)

The HTML contains four inline SVG charts and eight embedded qualitative
montages. It has no external image or stylesheet dependency.

For GitHub Pages, publish the main branch from the repository root. The root
index.html redirects directly to the final report.

## Headline results

Evaluation uses the fixed 3,490-image Carinthia-S defect-test split.

| Method | Mean IoU | Mean Dice | Test GT used for selection? |
|---|---:|---:|:---:|
| Heatmap + calibrated global threshold | 0.4372 | 0.5942 | No |
| Heatmap + per-image oracle threshold | 0.4924 | 0.6473 | Yes |
| Legacy SAM M0 | 0.5303 | Not measured | No |
| Tight component-box SAM | 0.6269 | 0.7127 | No |
| Final Selector | **0.6824** | **0.7871** | No |
| Tight/adaptive candidate oracle | 0.6875 | 0.7923 | Yes |

Additional context:

- image-weighted mean IoU: 0.6824;
- class-macro mean IoU: 0.5298;
- no-visible-defect false-positive rate: 0% on 45 held-out negatives;
- paired gain over tight component-box: +0.0554, 95% CI
  [+0.0508, +0.0606];
- paired gain over Legacy SAM M0: +0.1520, 95% CI
  [+0.1419, +0.1617].

The two oracle rows use test ground truth and are diagnostic only. The project
does not claim a comparison against every Carinthia-S method under identical
conditions.

## Method

~~~text
SEM image
   ↓
Pixelwise median/MAD anomaly heatmap
   ├── Tight component box → Frozen SAM ViT-H → SAM candidate
   └── Adaptive hysteresis + cleanup       → Heatmap candidate
                              ↓
                 27 GT-free inference features
                              ↓
             Calibrated logistic selector, frozen at test
                              ↓
                    Final binary defect mask
~~~

The SAM segmentation network is frozen and is not fine-tuned. The overall
system is not described as completely training-free because the logistic
selector is fitted on 874 defect-calibration and 45 negative-calibration
samples. Selector inputs and mask routing remain GT-free at inference.

## Dataset

Carinthia-S contains 4,591 SEM images with binary masks. Obtain it from the
[official Zenodo record](https://doi.org/10.5281/zenodo.16895427); the dataset
is not redistributed in this repository.

Expected local layout:

~~~text
data/
├── carinthia-s.csv
├── images/
└── masks/
~~~

Label 6 is treated as no-visible-defect, not as a verified conventional normal
production class. The dataset authors explain that these images may arise when
SEM misalignment captures a region adjacent to the actual defect.

## Repository layout

| Path | Contents |
|---|---|
| training_free/ | Current pipeline, selector, oracle analysis, report builder |
| heatmaps/ | Median/MAD heatmap baseline |
| sam_feedback/ | Legacy iterative prompt-feedback baseline |
| tests/ | CPU unit and integration tests |
| reports/ | Curated final report bundle |
| runpod/ | Optional GPU setup and legacy baseline runner |
| ARTIFACTS.md | Exact GitHub-versus-local artifact policy |

Data, checkpoints, virtual environments, masks, caches, logs, and raw experiment
directories are intentionally ignored. See [ARTIFACTS.md](ARTIFACTS.md).

## CPU environment and tests

Python 3.11 is recommended.

~~~bash
python3.11 -m venv .venv_cpu
.venv_cpu/bin/python -m pip install -r requirements.txt
CUDA_VISIBLE_DEVICES='' .venv_cpu/bin/python -m unittest discover -s tests -v
~~~

The audited suite passes 38 tests.

## Experiment entry points

The detailed commands and artifact dependencies are documented in
[training_free/README.md](training_free/README.md).

Main entry points:

- training_free.run_experiment: heatmap, adaptive masks, and SAM candidates;
- training_free.run_candidate_oracle: calibration-only candidate analysis;
- training_free.run_component_box_test: fixed tight component-box evaluation;
- training_free.run_cpu_selector: calibrated selector fit and frozen test run;
- training_free.run_heatmap_oracle: diagnostic per-image threshold upper bound;
- training_free.run_residual_completion: rejected Stage-2 calibration study;
- training_free.build_final_report: self-contained report generation.

SAM experiments require an official checkpoint and a CUDA/PyTorch environment.
The checkpoint is not committed. The scripts under runpod can download an
official checkpoint and validate the GPU environment.

## Rebuilding the report

The committed HTML can be viewed directly. A full rebuild additionally needs
the ignored dataset and canonical output directories listed in the report
guide.

~~~bash
.venv_cpu/bin/python -m training_free.build_final_report
python -m http.server 8000 --directory reports
~~~

Then open:

<http://localhost:8000/carinthia_s_final_report.html>

## Limitations

- Carinthia-S annotations used a SAM 2-assisted, expert-validated workflow, so
  another SAM-family evaluation may share some boundary prior.
- Label 6 is a dataset-specific no-visible-defect reference group.
- The pixelwise reference model benefits from spatially consistent acquisition
  and has not been validated across alignment shifts, production layers, SEM
  tools, or imaging conditions.
- End-to-end latency including the SAM ViT-H encoder has not been measured.
- Physical units cannot be claimed because traceable pixel-size calibration is
  unavailable.

## References

1. C. Kofler and V. Hasić, “Carinthia-S dataset,” Zenodo, version v1, 2025.
   <https://doi.org/10.5281/zenodo.16895427>
2. V. Hasić, C. Kofler, and S. Krivić, “Towards Explaining SEM Defect Image
   Classification,” ECAI 2025, pp. 5463–5470.
   <https://doi.org/10.3233/FAIA251487>
3. A. Kirillov et al., “Segment Anything,” ICCV 2023.
   <https://openaccess.thecvf.com/content/ICCV2023/html/Kirillov_Segment_Anything_ICCV_2023_paper.html>
4. N. Ravi et al., “SAM 2: Segment Anything in Images and Videos,” 2024.
   <https://arxiv.org/abs/2408.00714>

## License

No project license has been selected yet. Add a LICENSE file before presenting
the repository as open source. Dataset and model assets remain governed by
their upstream terms.
