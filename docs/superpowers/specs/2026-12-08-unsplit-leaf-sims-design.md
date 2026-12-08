# Un-splitting leaf simulator repos — Design

**Date:** 2026-12-08
**Author:** Eran (agmon) + Claude
**Status:** DRAFT — awaiting approval

## Intent & why

The RFC-0008 move split embedded simulators out of investigation workspaces into
their own `<repo>-sim` distributions. For repos with **real downstream consumers**
(viva-munk, viva-cpm) this paid off: consumers pin a stable simulator at a git ref
while the studies churn. For **leaf investigation repos with zero external
consumers**, the split bought nothing and cost a lot: two repos, two release
cadences, two CI pipelines, and a cross-repo git-tag pin dance — all for what is
essentially *one small showcase investigation plus its engine*. These are the
"funny situations" (`viva-lumenoid` + `viva-lumenoid-sim`, etc.).

This project reverses the split for the three confirmed leaves, re-joining each
`<repo>-sim` back into its workspace repo as **one hybrid repo**. The merged repo
keeps the good part of the split — a lean, framework-free simulator core — by
exposing a **simulator-only default install** with the investigation framework
behind a `[workspace]` extra. The split's packaging work is not thrown away; it
becomes the install contract of the merged repo.

## Goals

- Re-join each confirmed leaf pair into a single hybrid repo containing both the
  `viva_<pkg>` simulator package and the investigation workspace.
- The merged repo publishes **one** distribution. Its **default** install is
  simulator-only (`pip install <repo>` pulls the compute core and **zero**
  framework). The full investigation (dashboards, discovery-engine grading, run
  drivers) installs via `pip install <repo>[workspace]`. Engine extras
  (`[engines]`, `[tyssue-serve]`, …) carry over unchanged.
- Every study's `simulator:` pin points at the merged distribution at a new tag,
  plain (no `v-` prefix), so `git tag == pyproject version == study ref` and the
  L2 `simulator-pin` audit passes.
- The workspace test suite (unit + integration) is green in the single repo; the
  4 CI workflows and the dashboard/report publish flows work against the merged
  layout.
- The retired `<repo>-sim` repos are archived with a redirect, not deleted.

## Non-goals

- Touching `viva-munk`/`viva-munk-studies` or `viva-cpm`/`viva-cpm-studies`. These
  are consumer-facing inverted splits; reversing them would re-break downstream
  pins (v2ecoli, sms-ecoli, viva-casebook, viva-tumor-tcell, mosaic-compose,
  meta-modelers-guide, viva-tstmd, …). Out of scope.
- Any change to the simulator's *physics* or the studies' scientific content. This
  is a packaging/repo-topology change only.
- Re-grafting the `<repo>-sim` post-split commit history commit-by-commit.

## Anti-goals (would make this a failure even if it "works")

- Making the **default** install drag in `vivarium-workbench`/`discovery-engine`.
  Framework-free `import viva_<pkg>` is the whole point of keeping the split's
  gains; regressing it defeats the second ask.
- Breaking a consumer we didn't know about. Mitigation: org-wide GitHub code
  search before each merge (already done for all three: lumenoid-sim and
  island-sim have zero consumers; genesis-sim is imported only by viva-genesis).
- Leaving a study pinned at a dead `viva-lumenoid-sim` ref after the dist is
  retired.

## Constraints (standing, always in force)

- **No AI attribution, ever** — no `Co-Authored-By`/"Generated with" trailers on
  any commit or PR.
- Dedicated **worktree per task** off `origin/main`; canonical `~/code/<repo>` is
  read-only/shared. Verify `git branch --show-current` + short HEAD before every
  commit/push; `git log --oneline <base>..HEAD` must show only my commits.
- **Squash-merge** to main. **Never auto-merge**; Eran approves every merge
  explicitly in the current turn.
- Pin convention: **plain version string**, no `v-` prefix.
- Eran's email is private; never to external services without explicit approval.

## Approaches considered

**A. Snapshot-copy the package back (CHOSEN).** Copy the `viva_<pkg>/` tree + sim
tests from `<repo>-sim` HEAD into the workspace repo as one commit that references
the retired `-sim` SHAs. The workspace repo already retains the full pre-split
package history in its own log (the split was a `git rm` on this side), so only
the handful of post-split `-sim` commit *messages* are not reproduced — the
*content* is. Simple, no duplicate history, no filter-repo risk.

**B. Subtree-merge / graft the `-sim` history back.** Faithful per-commit history,
but the `-sim` repo's 57 commits are mostly the pre-split history it *inherited*
via `filter-repo`; grafting would duplicate everything already in the workspace
log. High complexity for ~8 commits of unique churn. Rejected.

**C. Keep repos split, add a `<repo>-sim` → `<repo>` shim distribution.** Doesn't
address the "two repos for one investigation" complaint at all. Rejected.

## Pilot (full): `viva-lumenoid`

Current state (verified on `origin/main`): `viva-lumenoid` is a metadata-only
wheel (dist name `lumenoid`, `version 0.1.0`, `bypass-selection = true`) with 8
studies (`bm-e1..e4`, `bm-r1..r4`) each pinning `viva-lumenoid-sim @ 0.1.0`.
`viva-lumenoid-sim` ships the `viva_lumenoid` package with a lean core +
`[workspace]`, `[engines]`, `[tyssue-serve]` extras. Zero consumers org-wide.

Steps:

1. **Worktree** `viva-lumenoid--unsplit` off `origin/main`.
2. **Bring the package back.** Copy `viva_lumenoid/` and the sim-only tests from
   `viva-lumenoid-sim` `origin/main` into the worktree. One commit, body naming the
   source SHAs.
3. **Rewrite `pyproject.toml`:**
   - Dist name `lumenoid` → **`viva-lumenoid`**.
   - Remove metadata-only / `bypass-selection`; ship `viva_lumenoid` as a real
     package (hatchling default inclusion — do **not** force-include data dirs).
   - **Default `dependencies`** = the `-sim`'s lean compute-only core
     (process-bigraph, numpy, scipy, plotly, matplotlib, simulariumio). No
     framework.
   - **`[project.optional-dependencies]`:** `workspace` = vivarium-workbench +
     viva-discovery-engine (carry the `-sim`'s version bounds +
     `override-dependencies`); `engines`, `tyssue-serve` verbatim from `-sim`.
   - Drop the now-pointless `viva-lumenoid-sim` dependency + its `[tool.uv.sources]`
     git pin + the `engines`/`tyssue-serve` indirection through `-sim`.
4. **Repoint studies.** All 8 `study.yaml` `simulator:` blocks:
   `package: viva-lumenoid-sim` → `viva-lumenoid`, `ref: "0.1.0"` → the new tag.
5. **Green the suite.** Run unit + integration tests in the merged repo
   (`uv run --no-sync` pattern the `-sim` CI used). Fix any `Path(__file__)`
   workspace-root walkers or linter source-scan assumptions the re-merge disturbs
   (expected to be minimal — the linter already guards for an un-importable
   framework, and re-adding the source *satisfies* the old gotcha rather than
   triggering it).
6. **CI.** Update `workspace-ci.yml`, `publish-dashboard.yml`,
   `publish-reports.yml`, `build-and-push.yml` to the single-repo layout; keep the
   setup-python + `LD_LIBRARY_PATH` approach for LAMMPS/Smoldyn/Tyssue dlopen.
7. **Version + tag.** Set `version` to the new release; after merge, tag it plain.
8. **PR** → squash-merge (Eran approves). After merge, confirm the dashboard/report
   publish workflows go green.
9. **Retire `viva-lumenoid-sim`.** Replace its README with a redirect pointer to
   `viva-lumenoid`; archive the repo (GitHub archive). Do not delete.

## Reusable "un-split" recipe (template for island, then genesis)

Same 9 steps. Per-target deltas:

- **`viva-island-biogeography`** (`viva_island_biogeography`): structurally
  identical to lumenoid (workspace metadata-only; `-sim` has the `[workspace]`
  extra; zero consumers). No LAMMPS/Tyssue engines → CI is simpler. Do this second
  to prove the template transfers.
- **`viva-genesis`** (`viva_genesis`): also a true leaf (genesis-sim imported only
  by viva-genesis). **Higher risk, do last:** genesis is a large, very active
  investigation with many live worktrees/concurrent sessions and a bigger study
  set, and it carries legacy **`v`-prefixed** pins (`v0.1.4`) that must be rewritten
  to plain on repoint. Coordinate timing so the merge doesn't collide with active
  genesis work; expect more study pins to touch and a longer test/CI pass.

## What's left to the builder

- Exact lean-core dependency list + version bounds: copy from each `-sim`'s
  `pyproject.toml` at merge time (don't hand-transcribe here).
- Whether any study pins a `-sim` ref other than the single current tag
  (re-grep at merge time; lumenoid is uniformly `0.1.0`).
- The specific new version number per repo (pick at release time; plain).
- Any repo-specific `__file__` walker or CI quirk surfaced by the green-suite step.
```

## Open question for approval

Builder-check: per "lean over ceremonious," I plan to self-review this doc as the
implementing builder rather than spawn a subagent reviewer. Flag if you'd rather I
spawn the independent check.
