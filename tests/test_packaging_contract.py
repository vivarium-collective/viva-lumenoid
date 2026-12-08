"""Packaging contract for the un-split viva-lumenoid distribution.

The merged repo ships ONE distribution (`viva-lumenoid`) whose DEFAULT install is
simulator-only: `import viva_lumenoid` must pull zero investigation framework.
The framework (vivarium-workbench + viva-discovery-engine) lives in the
`[workspace]` extra. These tests pin that invariant so a future edit can't quietly
drag the framework back into the core install.
"""

import pathlib
import tomllib

PY = pathlib.Path(__file__).resolve().parents[1] / "pyproject.toml"


def _cfg():
    return tomllib.loads(PY.read_text())


def test_distribution_is_viva_lumenoid():
    assert _cfg()["project"]["name"] == "viva-lumenoid"


def test_core_install_is_framework_free():
    core = " ".join(_cfg()["project"]["dependencies"])
    assert "vivarium-workbench" not in core
    assert "viva-discovery-engine" not in core
    # the sim package must not be pulled from the retired -sim distribution
    assert "viva-lumenoid-sim" not in core


def test_framework_lives_in_workspace_extra():
    ws = " ".join(_cfg()["project"]["optional-dependencies"]["workspace"])
    assert "vivarium-workbench" in ws
    assert "viva-discovery-engine" in ws


def test_package_is_shipped():
    assert _cfg()["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == [
        "viva_lumenoid"
    ]


def test_dockerfile_installs_the_package():
    """The container runs `vivarium-workbench serve` and studies reference their
    composites by dotted path (viva_lumenoid.composites.*). Now that viva_lumenoid
    is the ROOT project, a `uv sync --no-install-project` would skip installing it,
    so `import viva_lumenoid` would fail at serve time. The image must install it.
    """
    dockerfile = (pathlib.Path(__file__).resolve().parents[1] / "Dockerfile").read_text()
    sync_lines = [
        ln.strip()
        for ln in dockerfile.splitlines()
        if "uv sync" in ln and not ln.strip().startswith("#")
    ]
    assert sync_lines, "Dockerfile has no `uv sync` step"
    assert all(
        "--no-install-project" not in ln for ln in sync_lines
    ), f"Dockerfile uv sync must install the root package, got: {sync_lines}"
