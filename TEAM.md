# مين عمل إيه وفين شغله

| التاسك | الكود | الصفحة | المصدر | التغيير وقت النقل |
|---|---|---|---|---|
| 1 | `src/adapt_*`, `oracle`, `baseline_keypoints`, `truck_frame`, `zones`, `splits`, `viz` وأخواتهم، `notebooks/task1/` | `1_Data_Explorer.py` | `computer_vision`، ومطابق لـ `CV2_Project` في الكود | مسار الداتا الافتراضي في الصفحة |
| 2 | `src/morphology_geometry.py`, `src/morph_eval.py`, `scripts/run_member2_eval.py` | `2_Geometry_BEV.py` | كود أحمد | المسار الافتراضي واسم الصفحة، وإصلاح crash لما العربية متظهرش في الصورة |
| 3 | `src/detector_tracker.py`, `scripts/train_detector.py`, `scripts/evaluate_baselines.py` | `3_Detection_Tracking.py` | فولدر `member3_detection_tracking` | ولا حرف |
| 4 | `src/warning_model.py`, `src/detector_finetune.py` | `4_Warning_Evaluation.py` | `computer_vision` | الصفحة بقت تقرا من `src/app_io.py` |
| 5 | `app/app.py`, `src/app_io.py`, `src/scene_3d_open3d.py`, `scripts/run_pipeline.py` | `5_Scene_3D.py` | ريبو تاسك 5 بتاريخه | ولا حرف |
| ربط | `scripts/run_all.py`, `run_task4.py`, `convert_outputs.py` | | جديد | |

- `detector_finetune.py` جاي من نسخة تاسك 3 التانية، وتاسك 4 بيستورد منه `keyframes` بس.
- `docs/reference/` فيه النوتبوك الكاملة ونسخة تاسك 5 التانية ونتايج قديمة. للرجوع بس.
