MEMBER 2 (Morphology and Geometry) - WHERE EVERY FILE GOES
=============================================================
Unzip member2_code.zip INSIDE the project's "code" folder (the folder that already has src/, tests/, app/, configs/).
The zip keeps the same folder names, so each file lands in its place. Nothing existing is overwritten.

  member2_code.zip           goes to (inside code/)
  -------------------------  ------------------------------------------------
  src/morphology_geometry.py   code/src/morphology_geometry.py
  src/morph_eval.py            code/src/morph_eval.py
  tests/test_morphology_geometry.py   code/tests/test_morphology_geometry.py
  scripts/run_member2_eval.py  code/scripts/run_member2_eval.py   (create code/scripts/ if missing)
  app/pages/2_Morphology_Geometry.py  code/app/pages/2_Morphology_Geometry.py

WHAT EACH FILE DOES
-------------------
src/morphology_geometry.py
  The module itself. Input: one frame + the detections (with masks). Output: MorphGeometryOutput
  (ground_points_xy, truncated_flags, vehicle_3d_boxes, zone_hits; the four lists are parallel).
  Steps: clean the mask -> pick the contact pixel -> pixel_to_ground -> footprint/Box3D -> left/right/none.
  Entry points: process_frame(...) and make_geometry_fn(...) (adapter for oracle.run_full_oracle).
  The decisions (D1-D5) are written at the top of the file.

src/morph_eval.py
  Experiments only. Builds SIMULATED masks from the ground-truth 3D boxes, adds mask defects,
  perturbs the calibration, and computes errors and zone precision/recall/F1. Not used at run time.

scripts/run_member2_eval.py
  Runs the experiments on the DEV scenes only and writes the tables to outputs/member2/ (RESULTS.md + csv).
  Never touches the test split.

app/pages/2_Morphology_Geometry.py
  Streamlit page 2: frame viewer (mask, contact point, estimate vs ground truth) and the experiment tables.

tests/test_morphology_geometry.py
  32 tests (pytest). Uses the existing tests/conftest.py and tests/fake_nuscenes.py.

HOW TO RUN (from the code/ folder)
----------------------------------
  python -m pytest tests/test_morphology_geometry.py -q
  python scripts/run_member2_eval.py              # about 4 minutes, all experiments
  python scripts/run_member2_eval.py --only a6    # one experiment (a2 a6 yaw centre clipped cv)
  streamlit run app/pages/2_Morphology_Geometry.py

NEEDS: numpy, opencv-python, pandas, shapely, pyyaml, pytest, pyquaternion (and streamlit for the page).

IMPORTANT NOTES
---------------
1. Real detector masks are not connected yet. Until Member 3 delivers Detection.mask_path files, the module uses
   the bbox rectangle, and the experiments use masks simulated from ground truth. Numbers are therefore optimistic.
2. Default policy for masks cut by the image bottom: move the estimate 2.0 m toward the camera
   (MorphParams.clipped_policy="shift", clipped_shift_m=2.0). That value was chosen on DEV scenes with
   simulated masks. Re-check it once real masks exist.
3. Footprint heading is assumed parallel to the truck (yaw = 0). Class sizes are constants in the module,
   not in the frozen config.
4. Open question for the team: who owns zones.py / zone_hits, Member 2 or Member 4?
