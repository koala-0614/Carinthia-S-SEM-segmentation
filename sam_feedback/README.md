# Legacy iterative SAM prompt feedback

This module contains the original heatmap-to-SAM baseline retained for
comparison with the final calibrated routing pipeline.

Pipeline:

1. Normalize the anomaly heatmap and optionally apply local mean smoothing.
2. Select the maximum local response as the initial positive point.
3. Extract the high-confidence connected core and its tight box.
4. Predict M0 using the box and initial positive point.
5. Compare the current mask with high- and low-anomaly regions inside the box.
6. Add an adaptive positive or negative point and predict M1 through M3.

Several thresholds are exposed through FeedbackConfig and CLI arguments. The
defaults are adjusted for the smoothed SEM difference heatmaps used here.

## Prompt-only validation

This checks prompt construction without loading SAM:

~~~bash
python sam_feedback/iterative_prompt_feedback.py \
  --data-root data \
  --heatmap-dir heatmaps/output/difference_72/raw \
  --output-dir sam_feedback/output/prompts_72_sem \
  --prompt-only
~~~

## SAM inference

Install the official SAM package:

~~~bash
python -m pip install -r heatmaps/requirements-sam.txt
~~~

Example ViT-H run:

~~~bash
python sam_feedback/iterative_prompt_feedback.py \
  --data-root data \
  --heatmap-dir heatmaps/output/difference_72/raw \
  --checkpoint checkpoints/sam_vit_h_4b8939.pth \
  --model-type vit_h \
  --device cuda \
  --output-dir sam_feedback/output/sam_vit_h
~~~

Each sample directory contains M0 through M3 masks, prompt metadata, and an
optional candidate montage. The report contains per-step IoU and an oracle-best
diagnostic. Because the oracle uses GT, it is not presented as the final
deployable mask-selection rule.
