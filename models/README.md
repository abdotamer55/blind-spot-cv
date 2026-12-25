Fine-tuned detector weights go here as `yolov8n_seg_truck.pt`.

Pending: the teammate is fine-tuning now. `scripts/run_all.py` picks the file up
automatically once it is in place; no code change is needed. `*.pt` is gitignored on
purpose, so the weights never enter the repository.

If the file is missing, `scripts/run_all.py` calls `scripts/train_detector.py` to train
one - so do not run it on a machine where you do not want training to start.
