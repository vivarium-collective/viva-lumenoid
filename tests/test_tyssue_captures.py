"""The figure, GIF and Simularium helpers record a tyssue run that really advances.

The EulerSolver fires only once accumulated time reaches its interval, so a helper
that steps by a smaller dt records repeated copies of the same mesh. Each helper must
start from the built mesh and then move it at every recorded step. The 2D sheet is
left out: none of its vertices are free to move (see test_tyssue_composites.py).
"""
import numpy as np
import pytest

MOVING = ["tyssue_3d_monolayer", "closed_lumenoid"]
# Enough steps for rounding in the accumulated time (8 x 0.05) to skip one.
STEPS = 12


def _built(cid):
    """The unstepped composite: (epithelium, solver interval)."""
    for mod in ("tyssue", "vivarium_tyssue", "tables", "quantities"):
        pytest.importorskip(mod)
    from viva_lumenoid.study_figures import _r45_build
    comp = _r45_build(cid)
    return comp.state["Tyssue"]["instance"].eptm, float(comp.state["Tyssue"]["interval"])


def _assert_changes_every_step(values, what):
    change = [float(np.abs(np.asarray(b) - np.asarray(a)).max())
              for a, b in zip(values[:-1], values[1:])]
    assert min(change) > 0.0, f"{what} did not change at some steps: {change}"


@pytest.mark.parametrize("cid", MOVING)
@pytest.mark.parametrize("capture", ["gifs.capture_tyssue", "tyssue_simularium.tyssue_frames"])
def test_captured_frames_start_at_the_built_mesh_and_move(capture, cid):
    import importlib
    eptm, interval = _built(cid)
    module, name = capture.split(".")
    helper = getattr(importlib.import_module(f"viva_lumenoid.{module}"), name)
    frames = helper(f"viva_lumenoid.composites.{cid}", steps=STEPS)
    positions = [f["positions"] for f in frames]
    _assert_changes_every_step(positions, f"{cid} vertex positions")
    np.testing.assert_allclose(positions[0], eptm.vert_df[eptm.coords].to_numpy(dtype=float))
    np.testing.assert_allclose([f["t"] for f in frames], interval * np.arange(STEPS + 1))


def test_r5_run_returns_the_built_mesh_and_a_changing_volume():
    from viva_lumenoid.study_figures import _r5_monolayer_run
    built, _ = _built("tyssue_3d_monolayer")
    eptm, total_vol, _heights = _r5_monolayer_run(steps=STEPS)
    _assert_changes_every_step(total_vol, "total cell volume")
    assert len(total_vol) == STEPS + 1
    np.testing.assert_allclose(eptm.vert_df[eptm.coords].to_numpy(dtype=float),
                               built.vert_df[built.coords].to_numpy(dtype=float))


def test_e3_trace_starts_at_the_built_shell_and_changes():
    from viva_lumenoid.study_figures import _e3_lumen_trace
    eptm, interval = _built("closed_lumenoid")
    t, lumen_vol, _pressure, basal_area = _e3_lumen_trace(steps=STEPS)
    _assert_changes_every_step(lumen_vol, "lumen volume")
    _assert_changes_every_step(basal_area, "basal area")
    assert lumen_vol[0] == pytest.approx(eptm.settings["lumen_vol"])
    np.testing.assert_allclose(t, interval * np.arange(STEPS + 1))
