# Contributing

Five members, one repository, one frozen interface. These rules are the blueprint's
("Coordination Rules", section 6); they exist so nobody blocks anybody else.

## Branches

* `main` is always runnable: `python scripts/run_pipeline.py` and `streamlit run app/app.py`
  work on it.
* Work on a branch named after your module: `member1-data`, `member2-geometry`,
  `member3-tracking`, `member4-warning`, `member5-scene`.
* One member, one branch, **your own files only**. Never edit another member's module or page
  in your branch; if you need a change there, open an issue and ask.

## Pull requests

* Every change reaches `main` through a pull request, reviewed by **one other member**.
* Keep a pull request to one module. Mixed pull requests are split.
* A pull request states: what changed, which files, how it was tested, and whether it touches a
  frozen contract (see below).
* Merging needs the review; a reviewer checks the module's definition of done.

## Frozen contracts

`src/schemas.py`, `configs/system_config.yaml` and the `outputs/` layout are frozen. A change
to any of them needs the agreement of **all five members**, is announced in the team channel,
and lands in its own pull request that touches nothing else.

Fixtures in `fixtures/` are the JSON copy of each schema and are updated together with it.

## Definition of done for a module

1. Unit tests pass on the mock fixtures.
2. The function signatures match `src/schemas.py`.
3. The module is documented in the README.
4. Its web page loads with real outputs.
5. Any number it produces carries its provenance (`real` or `synthetic`).

## Files that are never committed

* `data/raw/` and `data/adapted/`: the dataset is large, licensed for academic use, and not
  ours to redistribute. `data/` is gitignored.
* `outputs/`: generated. Only `outputs/README.md` and the `.gitkeep` files are tracked.
* Anything with a credential, a token, a password, a personal access token or a `.env` file.

## Working on a page

Each page is one file in `app/pages/` and one owner. The shell (`app/app.py`) provides the
shared sidebar and the cached loaders; a page imports them and adds content:

```python
from app.app import sidebar_controls, require_outputs, load_tracks

selection = sidebar_controls()          # scene / camera / frame, shared through session state
require_outputs(selection)              # polite stop + the command that produces outputs
tracks = load_tracks(selection["outputs_dir"], selection["scene"], selection["camera"])
```

A page reads `outputs/` and nothing else: no model runs in the app, no hard-coded paths, and
the scene/camera/frame selection comes from the shared sidebar.

## Daily sync

Fifteen minutes: what is done, what is blocked, and whether any schema or config change is
proposed.
