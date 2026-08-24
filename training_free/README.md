# Frozen-SAM SEM segmentation experiments

This package implements the Carinthia-S experiment sequence behind the final
report. The segmentation network remains frozen, while the final logistic
router is fitted on calibration data and frozen before test evaluation.

## Evaluation discipline

- The split is deterministic with seed 42.
- Configuration and selector decisions use 874 defect-calibration and 45
  negative-calibration samples.
- Test GT is read only after candidate generation and frozen routing.
- Per-image threshold and candidate oracles are diagnostic and are never
  deployable results.
- Labels 2 and 5 are reported descriptively because they are extremely rare.

## Local prerequisites

Expected paths:

~~~text
data/
├── carinthia-s.csv
├── images/
└── masks/

checkpoints/
└── sam_vit_h_4b8939.pth
~~~

The dataset and checkpoint are deliberately excluded from Git. See the root
README and ARTIFACTS.md.

For CPU tests, selector fitting, oracle analysis, and report generation:

~~~bash
python3.11 -m venv .venv_cpu
.venv_cpu/bin/python -m pip install -r requirements.txt
~~~

SAM candidate generation additionally requires PyTorch, CUDA for practical
full runs, and the official Segment Anything package. The runpod setup scripts
provide one GPU environment path.

## 1. Heatmap, adaptive, and SAM candidates

Run the main candidate experiment:

~~~bash
CUDA_VISIBLE_DEVICES=0 python -m training_free.run_experiment \
  --data-root data \
  --output-dir outputs_training_free_v2 \
  --method all \
  --phase all \
  --checkpoint checkpoints/sam_vit_h_4b8939.pth \
  --device cuda
~~~

Available methods include adaptive heatmap masks and dense/box-prompted SAM
variants. Use the CLI help for the complete current option set:

~~~bash
python -m training_free.run_experiment --help
~~~

## 2. Calibration-only candidate oracle

This stage compares dense-only, dominant-component tight-box, and adaptive
candidates on defect calibration. It caches candidates for resumability.

~~~bash
CUDA_VISIBLE_DEVICES=0 python -m training_free.run_candidate_oracle \
  --data-root data \
  --source-experiment-dir outputs_shape_routed_sam_v1 \
  --output-dir outputs_candidate_oracle_v1 \
  --checkpoint checkpoints/sam_vit_h_4b8939.pth \
  --device cuda
~~~

## 3. Tight component-box test candidate

~~~bash
CUDA_VISIBLE_DEVICES=0 python -m training_free.run_component_box_test \
  --data-root data \
  --source-experiment-dir outputs_shape_routed_sam_v1 \
  --output-dir outputs_component_box_test_v1 \
  --checkpoint checkpoints/sam_vit_h_4b8939.pth \
  --device cuda
~~~

The accepted tight candidate records mean IoU 0.6269 and mean Dice 0.7127.

## 4. Calibrated GT-free selector

This CPU stage reuses saved tight and adaptive masks. It creates deterministic
five-fold out-of-fold calibration predictions, fits the predeclared selector
candidates, freezes the policy, and then evaluates the test split.

~~~bash
.venv_cpu/bin/python -m training_free.run_cpu_selector \
  --data-root data \
  --source-experiment-dir outputs_shape_routed_sam_v1 \
  --candidate-dir outputs_candidate_oracle_v1 \
  --tight-test-dir outputs_component_box_test_v1 \
  --adaptive-test-dir outputs_training_free_v2 \
  --output-dir outputs_cpu_selector_v1
~~~

The retained logistic selector uses 27 GT-free features and probability margin
0.6. Its final defect-test results are mean IoU 0.6824 and mean Dice 0.7871.

## 5. Heatmap threshold oracle

This diagnostic chooses the exact best realizable threshold independently for
each sample using GT. It is an upper bound for per-image scalar thresholding,
not an inference method.

~~~bash
.venv_cpu/bin/python -m training_free.run_heatmap_oracle \
  --data-root data \
  --source-experiment-dir outputs_shape_routed_sam_v1 \
  --output-dir outputs_heatmap_oracle_v1 \
  --role defect_test
~~~

The recorded result is mean IoU 0.4924 and mean Dice 0.6473.

## 6. Residual completion study

~~~bash
.venv_cpu/bin/python -m training_free.run_residual_completion \
  --output-dir outputs_residual_completion_v1
~~~

All four predeclared residual gates reduced calibration performance, so this
stage stops before test evaluation by design.

## 7. Final report

The committed HTML is self-contained. Rebuilding it requires the dataset and
canonical ignored output directories:

~~~bash
.venv_cpu/bin/python -m training_free.build_final_report
~~~

Outputs:

~~~text
reports/carinthia_s_final_report.html
reports/carinthia_s_final_report.md
reports/carinthia_s_final_report.metrics.json
~~~

## Tests

~~~bash
CUDA_VISIBLE_DEVICES='' .venv_cpu/bin/python -m unittest discover -s tests -v
~~~

The audited CPU suite contains 38 passing tests covering split isolation,
feature-schema parity, candidate caching, selector serialization, residual
gates, heatmap oracle behavior, metrology helpers, and report SVG escaping.
