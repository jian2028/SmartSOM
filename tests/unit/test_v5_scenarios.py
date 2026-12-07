"""The checked-in V5 scenarios load, are open, and match their generator."""

import importlib.util
from pathlib import Path

import pytest

from smartsom.config.scenario_authoring import load_scene

ROOT = Path(__file__).resolve().parents[2]
FILES = sorted((ROOT / "configs/scenarios/v5").glob("*.yaml"))


def generator():
    spec = importlib.util.spec_from_file_location(
        "build_v5_scenarios", ROOT / "scripts/build_v5_scenarios.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_source_has_one_checked_in_file():
    build = generator()
    expected = sorted(f"{name}-pud-open-midio.yaml" for name in build.SOURCES)
    assert [path.name for path in FILES] == expected


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_v5_scenario(path):
    build = generator()
    scene, _ = load_scene(path)
    factory, _ = scene.expand()
    data = scene.model_dump(mode="json", by_alias=True)["factory"]
    assert data["grid"]["blocked_cells"] == []
    ports = {p["port_id"]: p["cell"] for p in data["ports"]}
    width = data["grid"]["width"]
    assert {k: ports[k] for k in build.IO_ROWS} == {
        "input_0": {"x": 1, "y": 3},
        "input_1": {"x": 1, "y": 8},
        "output_0": {"x": width - 2, "y": 3},
        "output_1": {"x": width - 2, "y": 8},
    }
    target, text = build.render(path.name.removesuffix("-pud-open-midio.yaml"))
    assert target == path
    assert path.read_text() == text


def test_generator_rejects_port_collision():
    import yaml

    build = generator()
    data = yaml.safe_load(
        (build.SOURCE_DIR / "small-k4-agv5-pud-mixed.yaml").read_text()
    )
    data["factory"]["machines"]["items"][0]["position"] = {"x": 1, "y": 3}
    with pytest.raises(ValueError, match="collides"):
        build.convert("small-k4-agv5", data)
