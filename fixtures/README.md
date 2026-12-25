# fixtures/

The team's frozen mock fixtures, one per schema (schema 2.0). Copied **verbatim** from the
team's `code/` folder and shared by all five members, so every module can be built and tested
before the others exist.

| File | Schema | What it is |
|------|--------|------------|
| `adapted_frame_example.json` | `AdaptedFrame` + `GTObject` | One real adapted frame from `scene-0916`, `CAM_FRONT_RIGHT`: calibration, 46 annotated vehicles with truck-frame positions, zones, TTC fields and rule-based warning states. |
| `mock_morph_geometry_output.json` | `MorphGeometryOutput` | One refined mask's worth of geometry output (Member 2's contract). |
| `mock_tracked_target.json` | `TrackedTarget` | One tracked vehicle with its zone, lateral gap and TTC fields (Member 3's contract). |
| `mock_warning_decision.json` | `WarningDecision` | One frame's warning state and state probabilities (Member 4's contract). |

`adapted_frame_example.json` is a **real** record, so the pipeline can be run end to end on
real geometry. The other three are illustrative mock values and carry no meaning; they exist
to fix the shape of each contract.

Do not edit these files. A change to a schema lands with its fixture, in the same pull
request, and needs the agreement of all five members.
