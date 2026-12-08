# Un-split viva-lumenoid — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Re-join `viva-lumenoid-sim` back into `viva-lumenoid` as one hybrid repo whose default install is simulator-only and whose investigation framework lives behind a `[workspace]` extra.

**Architecture:** Snapshot-copy the `viva_lumenoid/` package from `viva-lumenoid-sim` into the workspace repo (the identical test suite already lives here), rebase the workspace's `pyproject.toml` on the `-sim`'s lean-core + extras packaging (renamed to the `viva-lumenoid` distribution), repoint the 8 study `simulator:` pins, green the existing suite against the merged layout, update CI. Tagging and archiving `viva-lumenoid-sim` are post-merge, Eran-gated.

**Tech Stack:** Python 3.11+, hatchling, uv, pytest, process-bigraph / bigraph-schema, GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-08-unsplit-leaf-sims-design.md`

## Global Constraints

- **No AI attribution, ever** — no `Co-Authored-By`/"Generated with" trailers on any commit or PR.
- Work only in worktree `~/code/viva-lumenoid--unsplit` on branch `chore/unsplit-lumenoid-sim` (off `origin/main`, base `9a24af9`). Never commit in the canonical `~/code/viva-lumenoid`. Before every commit: verify `git branch --show-current` + short HEAD; `git log --oneline origin/main..HEAD` shows only our commits.
- Pin convention: **plain version string**, no `v-` prefix — `git tag == pyproject version == study ref`.
- **Default install must stay framework-free:** `[project].dependencies` contains the compute core only; `vivarium-workbench` and `viva-discovery-engine` live ONLY in the `[workspace]` extra. This is the load-bearing invariant — Task 1 pins it with a test.
- Squash-merge to main; **never auto-merge**; Eran approves the merge explicitly.
- Source of packaging truth is the two live `pyproject.toml` files, read at execution time — copy exact dep lists from them, do not hand-transcribe from this plan.

## Review Focus

- **Undiscovered consumer** still pinning `viva-lumenoid-sim`. Org-wide GitHub search found zero, but re-run it before archiving the `-sim` repo; a surviving pin would break on archive.
- **`[engines]` / `[tyssue-serve]` extras must still resolve** after dropping the `viva-lumenoid-sim[engines]` indirection — the merged pyproject must carry the `-sim`'s own `[tool.uv.sources]` for `viva-lammps`/`viva-smoldyn`/`vivarium-workbench`, or the extras break.
- **`[workspace]` install resolves** without the old `viva-lumenoid-sim` git source (the workspace scripts import workbench + discovery-engine + pyyaml/jsonschema/jinja2/pypdf).
- **L2 `simulator-pin` audit** compares `ref` to the version string literally — a mismatch or a stray `v-` prefix fails it.
- **Dashboard/report publish** workflows go green after merge (a triggered run ≠ a successful one).

---

### Task 1: Bring the package back + make it a real sim-only distribution

**Files:**
- Create: `viva_lumenoid/**` (copied from `viva-lumenoid-sim` `origin/main`)
- Modify: `pyproject.toml`
- Test: `tests/test_packaging_contract.py` (new)

**Interfaces:**
- Consumes: nothing (first task).
- Produces: an installable `viva-lumenoid` distribution shipping the `viva_lumenoid` package; `[workspace]`, `[engines]`, `[tyssue-serve]`, `dev` extras; the invariant that core deps exclude framework.

- [ ] **Step 1: Write the failing packaging-contract test**

```python
# tests/test_packaging_contract.py
import tomllib, pathlib

PY = pathlib.Path(__file__).resolve().parents[1] / "pyproject.toml"

def _cfg():
    return tomllib.loads(PY.read_text())

def test_distribution_is_viva_lumenoid():
    assert _cfg()["project"]["name"] == "viva-lumenoid"

def test_core_install_is_framework_free():
    core = " ".join(_cfg()["project"]["dependencies"])
    assert "vivarium-workbench" not in core
    assert "viva-discovery-engine" not in core

def test_framework_lives_in_workspace_extra():
    ws = " ".join(_cfg()["project"]["optional-dependencies"]["workspace"])
    assert "vivarium-workbench" in ws
    assert "viva-discovery-engine" in ws

def test_package_is_shipped():
    assert _cfg()["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == ["viva_lumenoid"]
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cd ~/code/viva-lumenoid--unsplit && uv run --no-sync python -m pytest tests/test_packaging_contract.py -v`
Expected: FAIL — name is `lumenoid`, core deps still contain the framework (via `viva-lumenoid-sim`), no `packages` key (metadata-only / `bypass-selection`).

- [ ] **Step 3: Copy the package source back**

Copy `viva_lumenoid/` from `viva-lumenoid-sim` `origin/main` into the worktree (e.g. `git -C ../viva-lumenoid-sim archive origin/main viva_lumenoid | tar -x -C .`). Do NOT copy `tests/` — the identical suite is already present.

- [ ] **Step 4: Rewrite `pyproject.toml`**

Base it on `viva-lumenoid-sim`'s `pyproject.toml` (the lean-core template), with these edits:
- `name = "viva-lumenoid"`; bump `version` to a new plain value (suggest `0.2.0`); keep the workspace's richer `description`.
- `[project].dependencies` = the `-sim`'s compute-only core verbatim (process-bigraph, bigraph-schema, bigraph-viz, numpy, scipy, matplotlib, plotly, simulariumio).
- `[project.optional-dependencies]`:
  - `workspace` = the `-sim`'s `workspace` list **plus** the workspace tooling deps that were in the old workspace core (`pyyaml>=6.0`, `jsonschema[format-nongpl]>=4.21`, `jinja2>=3.1`, `pypdf>=4.0`).
  - `engines` = the `-sim`'s `engines` list verbatim (`viva-lammps`, `viva-smoldyn`, `lammps`).
  - `tyssue-serve`, `dev` = verbatim from `-sim`.
- Remove `[tool.hatch.build.targets.wheel] bypass-selection = true`; replace with `packages = ["viva_lumenoid"]`.
- Keep `[tool.hatch.metadata] allow-direct-references = true`.
- `[tool.uv.sources]` = the `-sim`'s sources (`viva-lammps`, `viva-smoldyn`, `vivarium-workbench`) plus any the workspace scripts still need (`viva-superpowers`, `viva-simularium` if still referenced). Drop the `viva-lumenoid-sim` source entirely.
- Keep `[tool.uv] override-dependencies = ["viva-discovery-engine>=0.3,<0.4"]`.

- [ ] **Step 5: Install the merged repo editable, then verify green**

The worktree has no synced venv for the merged package yet. Install it first:
`cd ~/code/viva-lumenoid--unsplit && uv pip install -e ".[workspace,dev]"` (add `,engines,tyssue-serve` only where an engine-dependent test needs them; those pull LAMMPS/Tyssue system libs). Then:
`uv run --no-sync python -m pytest tests/test_packaging_contract.py -v && uv run --no-sync python -c "import viva_lumenoid; print(viva_lumenoid.__file__)"`
Expected: PASS; import resolves to the in-repo `viva_lumenoid/__init__.py` (NOT a site-packages `viva-lumenoid-sim`).

- [ ] **Step 6: Commit**

```bash
git add viva_lumenoid pyproject.toml tests/test_packaging_contract.py
git commit -m "chore(packaging): re-merge viva_lumenoid package; sim-only default install, framework behind [workspace]"
```
Commit body references the source `viva-lumenoid-sim` SHA.

---

### Task 2: Repoint the 8 study simulator pins to the merged distribution

**Files:**
- Modify: `workspace/studies/{bm-e1-actomyosin-cortex,bm-e2-actin-adhesion-collagen,bm-e3-closed-3d-lumenoid,bm-e4-feedback-predictions,bm-r1-published-tissue-baseline,bm-r2-collagen-network-rheology,bm-r3-network-expansion-supply,bm-r4-coupled-2d-epithelium}/study.yaml`
- Test: `tests/test_study_pins.py` (new)

**Interfaces:**
- Consumes: the `viva-lumenoid` distribution + version from Task 1.
- Produces: every study's `simulator:` block pointing at `viva-lumenoid` at the new version (L2-audit-valid).

- [ ] **Step 1: Write the failing pin test**

```python
# tests/test_study_pins.py
import tomllib, pathlib, yaml  # PyYAML available via [workspace]/[dev]

ROOT = pathlib.Path(__file__).resolve().parents[1]
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
STUDIES = sorted((ROOT / "workspace" / "studies").glob("*/study.yaml"))

def test_every_study_pins_merged_dist_at_current_version():
    assert STUDIES, "no studies found"
    for s in STUDIES:
        sim = yaml.safe_load(s.read_text()).get("simulator", {})
        assert sim.get("package") == "viva-lumenoid", s
        assert str(sim.get("ref")) == VERSION, (s, sim.get("ref"), VERSION)
```

- [ ] **Step 2: Run to verify it fails**

Run: `uv run --no-sync python -m pytest tests/test_study_pins.py -v`
Expected: FAIL — pins are `viva-lumenoid-sim` / `ref: "0.1.0"`.

- [ ] **Step 3: Edit the 8 `study.yaml` `simulator:` blocks**

Set `package: viva-lumenoid` and `ref: "<version from pyproject>"` (plain). Leave `registry: git`.

- [ ] **Step 4: Run to verify it passes**

Run: `uv run --no-sync python -m pytest tests/test_study_pins.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add workspace/studies/*/study.yaml tests/test_study_pins.py
git commit -m "chore(studies): repoint simulator pins to viva-lumenoid@<version>"
```

---

### Task 3: Green the full existing suite + update CI to the merged layout

**Files:**
- Modify (as needed): modules using `Path(__file__).parents[N]` to reach the workspace root; `scripts/lint-workspace.py` source-scan guard
- Modify: `.github/workflows/{workspace-ci,publish-dashboard,publish-reports,build-and-push}.yml`

**Interfaces:**
- Consumes: the merged package + repointed studies.
- Produces: a green in-repo suite and CI workflows that build/test/publish against the single-repo layout.

- [ ] **Step 1: Run the full suite against the merged layout**

Run: `uv run --no-sync python -m pytest -q 2>&1 | tee /tmp/lumenoid_suite.txt; tail -40 /tmp/lumenoid_suite.txt`
Expected: collection succeeds (package imports from source). Record failures.

- [ ] **Step 2: Root-cause each failure (REQUIRED SUB-SKILL: superpowers:systematic-debugging)**

Likely only layout-sensitive breakage: a `Path(__file__)` workspace-root walker that assumed the package was pip-installed elsewhere, or the linter's package-source guard. Fix at the source, not by skipping tests.

- [ ] **Step 3: Re-run the full suite to verify green**

Run: `uv run --no-sync python -m pytest -q`
Expected: PASS (pristine; no new warnings introduced by the merge).

- [ ] **Step 4: Update the 4 CI workflows**

Remove any step that installs `viva-lumenoid-sim` as a separate git dependency; install this repo (`uv pip install -e ".[workspace,dev]"`, plus engine extras where the job needs them). Preserve the setup-python + `LD_LIBRARY_PATH` approach for LAMMPS/Smoldyn/Tyssue dlopen. Keep the `workspace/**`-triggered dashboard/report publish triggers.

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "ci: run suite + publish against merged single-repo layout"
```

---

## Post-merge (Eran-gated — NOT part of worktree execution)

These are outward-facing / hard-to-reverse and happen only with Eran's explicit go-ahead, after the PR is reviewed and squash-merged:

1. Tag the merge commit on `main` with the plain version (e.g. `0.2.0`) and push the tag.
2. Confirm the dashboard + report publish workflows go green on `main`.
3. Re-run the org-wide consumer search for `viva-lumenoid-sim`; if still zero, **archive** the `viva-lumenoid-sim` repo and replace its README with a redirect pointer to `viva-lumenoid`. Do not delete.
4. `git worktree remove ~/code/viva-lumenoid--unsplit` and delete the branch.
