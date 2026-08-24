# Optional RunPod GPU runner

These scripts provision a CUDA environment and reproduce the original
normal-reference heatmap plus iterative SAM baseline. They are retained as
legacy baseline infrastructure; the calibrated Final Selector requires the
additional stages documented in training_free/README.md.

The scripts derive the repository root from their own location, so the clone
may live anywhere. For safety, data, checkpoints, and outputs must remain
inside that repository root.

## Prerequisites

- A CUDA-enabled PyTorch RunPod image
- At least 10 GiB free after the repository and dataset are present
- The complete Carinthia-S dataset under data/

The dataset is not included in Git. Download it from:

<https://doi.org/10.5281/zenodo.16895427>

Expected layout:

~~~text
data/
├── carinthia-s.csv
├── images/
└── masks/
~~~

## 1. Setup

From the repository root:

~~~bash
MODEL_TYPE=vit_h bash runpod/setup.sh
~~~

The setup installs non-PyTorch dependencies, downloads the official SAM
checkpoint, checks CUDA, validates all 4,591 image/mask pairs, and checks
available disk space. It assumes the base image already provides compatible
PyTorch and torchvision builds.

## 2. Smoke test

~~~bash
MODEL_TYPE=vit_h bash runpod/run_smoke.sh
~~~

This generates one heatmap per defect label and runs five iterative-SAM samples
with visual artifacts. Inspect:

~~~text
outputs_runpod/smoke_heatmaps/
outputs_runpod/smoke_sam_vit_h/
~~~

## 3. Full legacy baseline

Use tmux or another persistent shell:

~~~bash
MODEL_TYPE=vit_h bash runpod/run_full.sh 2>&1 | tee outputs_runpod/full.log
~~~

The command generates 4,364 defect heatmaps and runs the iterative prompt
feedback baseline. Completed SAM samples are skipped when resumed.

This is not the final calibrated routing pipeline. Continue with the experiment
sequence in training_free/README.md to reproduce the tight component-box,
adaptive candidate, calibrated selector, and diagnostic oracle results.

For a smaller integration test, use MODEL_TYPE=vit_b consistently in setup,
smoke, and full commands.
