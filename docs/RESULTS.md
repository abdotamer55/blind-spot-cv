# Final results (real nuScenes mini, full run)

Run with `scripts/run_all.py` on Colab (T4) using the fine-tuned `yolov8n_seg_truck.pt`.
Test split: 4 scenes, so treat the numbers as a small sample. `Markov` is fitted on dev, so dev numbers are optimistic.

## Detector (before / after fine-tuning)

| split | model | precision | recall |
|---|---|---|---|
| dev | COCO, untouched | 0.534 | 0.410 |
| dev | fine-tuned | 0.828 | 0.584 |
| test | COCO, untouched | 0.547 | 0.421 |
| test | fine-tuned | 0.734 | 0.501 |

## Warning models

| split | model | accuracy | macro F1 | zone recall | ID switches |
|---|---|---|---|---|---|
| dev | Markov | 0.916 | 0.811 | 0.362 | 92 |
| dev | rule FSM | 0.874 | 0.609 | 0.362 | 92 |
| test | Markov | 0.778 | 0.545 | 0.218 | 45 |
| test | rule FSM | 0.769 | 0.530 | 0.218 | 45 |

## Zone occupied? Pipeline against the keypoint baseline (all keyframes)

| split | frames | predictor | precision | recall | F1 |
|---|---|---|---|---|---|
| dev | 944 | detector pipeline | 0.965 | 0.749 | 0.843 |
| dev | 944 | keypoint baseline | 0.133 | 0.404 | 0.201 |
| dev | 944 | always positive | 0.194 | 1.000 | 0.325 |
| test | 632 | detector pipeline | 0.658 | 0.480 | 0.555 |
| test | 632 | keypoint baseline | 0.158 | 0.840 | 0.266 |
| test | 632 | always positive | 0.158 | 1.000 | 0.273 |

The keypoint baseline does not beat "always positive" on this label and should be reported as a weak baseline.
The notebook in `docs/reference/` shows 0.354 on test because it reused an older table with only 342 of these frames.
