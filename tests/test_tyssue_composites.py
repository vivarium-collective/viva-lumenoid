"""Tyssue composites (E3 closed lumenoid) over the vivarium-tyssue engine.

Proves the EulerSolver-over-a-geometry wiring resolves and steps from
viva-lumenoid, using the merged LumenoidGeometry + a vendored lumenoid mesh.
Skips cleanly when the optional tyssue runtime stack is absent (CI without it).
"""
import pytest


def _need_tyssue():
    for mod in ("tyssue", "vivarium_tyssue", "tables", "quantities"):
        pytest.importorskip(mod)


def test_closed_lumenoid_registered():
    import viva_lumenoid.composites  # noqa: F401
    from process_bigraph.composite_generator import _REGISTRY
    assert "viva_lumenoid.composites.closed_lumenoid" in _REGISTRY


def _build(cid, interval_scale=1.0):
    """Build a registered tyssue composite; return (composite, EulerSolver node).

    ``interval_scale`` multiplies the composite's default solver interval.
    """
    import viva_lumenoid.composites  # noqa: F401  (registers generators)
    from process_bigraph.composite_generator import (
        _REGISTRY, apply_core_extensions, build_generator,
    )
    from bigraph_schema import allocate_core
    from process_bigraph import Composite

    entry = _REGISTRY[f"viva_lumenoid.composites.{cid}"]
    core = apply_core_extensions(entry, allocate_core())  # registers the tyssue engine
    doc = build_generator(entry, None, core=core)
    state = doc["state"] if isinstance(doc, dict) and "state" in doc else doc
    if interval_scale != 1.0:
        state["Tyssue"]["interval"] = interval_scale * state["Tyssue"].get("interval", 1.0)
    comp = Composite({"state": state}, core=core)
    return comp, comp.state["Tyssue"]["instance"]


def _step(comp, n_steps=1):
    """Advance the composite n_steps solver intervals (each Euler step must not raise).

    The EulerSolver fires only once accumulated time reaches its interval, so updates
    that add up to less never call it and the mesh silently stays at its initial state.
    """
    interval = float(comp.state["Tyssue"]["interval"])
    for _ in range(n_steps):
        comp.update({}, interval)


def _build_and_step(cid, step=True, n_steps=1):
    comp, node = _build(cid)
    if step:
        _step(comp, n_steps)
    return node


def _finite_positive(df, col):
    """A dataframe column is finite and strictly positive across all rows."""
    import numpy as np
    assert col in df.columns, f"missing column {col!r}"
    v = np.asarray(df[col], dtype=float)
    assert np.isfinite(v).all(), f"{col}: non-finite values present"
    assert (v > 0).all(), f"{col}: non-positive values present"
    return v


def test_closed_lumenoid_runs():
    _need_tyssue()
    node = _build_and_step("closed_lumenoid")
    assert node.eptm.Nc > 0 and node.eptm.Nf > 0  # lumenoid mesh loaded + stepped
    # E3 evidence contract: a closed shell with finite, positive per-cell geometry.
    _finite_positive(node.eptm.cell_df, "area")
    _finite_positive(node.eptm.cell_df, "vol")


def test_tyssue_3d_monolayer_runs():
    _need_tyssue()
    node = _build_and_step("tyssue_3d_monolayer")
    assert node.eptm.Nc > 0 and node.eptm.Nf > 0  # 3D monolayer loaded + stepped
    # R5 evidence contract: explicit per-cell volumes emerge finite and positive.
    _finite_positive(node.eptm.cell_df, "area")
    _finite_positive(node.eptm.cell_df, "vol")


def test_tyssue_2d_sheet_runs():
    # R4 steps thanks to the numpy-2.x 2D-cross shim in tyssue_coupling.
    _need_tyssue()
    node = _build_and_step("tyssue_2d_sheet")
    assert node.eptm.Nf > 0
    # R4 evidence contract: every cell-face carries a finite, positive basal area
    # and an explicit finite height degree of freedom.
    _finite_positive(node.eptm.face_df, "area")
    import numpy as np
    heights = np.asarray(node.eptm.face_df["height"], dtype=float)
    assert np.isfinite(heights).all(), "face height: non-finite values present"


def _max_vertex_displacement(cid, n_steps=3):
    """Step a composite through _step and return how far its vertices moved."""
    import numpy as np
    comp, node = _build(cid)
    eptm = node.eptm
    before = eptm.vert_df[eptm.coords].to_numpy(dtype=float).copy()
    _step(comp, n_steps)
    after = eptm.vert_df[eptm.coords].to_numpy(dtype=float)
    assert np.isfinite(after).all(), f"{cid}: non-finite vertex positions after stepping"
    return float(np.abs(after - before).max())


@pytest.mark.parametrize("cid", ["tyssue_3d_monolayer", "closed_lumenoid"])
def test_tyssue_composite_vertices_move_when_stepped(cid):
    """Stepping must actually run the EulerSolver: vertices move. (The solver fires
    only once accumulated time reaches its interval; below that, geometry stays frozen.)"""
    _need_tyssue()
    assert _max_vertex_displacement(cid) > 0.0, f"{cid}: no vertex moved; the solver did not run"


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "workspace/datasets/cross_section.hf5 stores vert_df.is_active as NaN, and tyssue "
    "sets eptm.active_verts once at construction from is_active == 1, so the "
    "EulerSolver has 0/24 movable vertices. Remove this mark when the mesh is fixed."))
def test_tyssue_2d_sheet_vertices_move_when_stepped():
    _need_tyssue()
    assert _max_vertex_displacement("tyssue_2d_sheet") > 0.0


@pytest.mark.parametrize("cid", ["tyssue_3d_monolayer", "closed_lumenoid"])
def test_tyssue_default_interval_is_resolved(cid):
    """Halving the default solver interval must not change the relaxed shape: the
    RMS vertex difference at t = 1 stays below 5% of the RMS displacement."""
    import numpy as np
    _need_tyssue()

    def positions_after(t_end, interval_scale):
        comp, node = _build(cid, interval_scale)
        eptm = node.eptm
        start = eptm.vert_df[eptm.coords].to_numpy(dtype=float).copy()
        comp.run(t_end)
        return start, eptm.vert_df[eptm.coords].to_numpy(dtype=float).copy()

    def rms(d):
        return float(np.sqrt((d ** 2).sum(axis=1).mean()))

    start, default = positions_after(1.0, 1.0)
    _, halved = positions_after(1.0, 0.5)
    error = rms(default - halved) / rms(halved - start)
    assert error < 0.05, f"{cid}: halving the interval changes the shape by {error:.1%}"


def test_tyssue_composites_step_stably():
    """Stepping several Euler steps keeps per-cell geometry finite (no NaN/blow-up)."""
    _need_tyssue()
    import numpy as np
    for cid, df_attr, cols in (
        ("tyssue_2d_sheet", "face_df", ("area",)),
        ("tyssue_3d_monolayer", "cell_df", ("area", "vol")),
        ("closed_lumenoid", "cell_df", ("area", "vol")),
    ):
        node = _build_and_step(cid, n_steps=5)
        df = getattr(node.eptm, df_attr)
        for col in cols:
            v = np.asarray(df[col], dtype=float)
            assert np.isfinite(v).all(), f"{cid}.{df_attr}.{col}: NaN/inf after 5 steps"
            assert (v > 0).all(), f"{cid}.{df_attr}.{col}: non-positive after 5 steps"
