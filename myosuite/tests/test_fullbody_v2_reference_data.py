"""External reference data: lookup, error, and which builds need none of it."""

from __future__ import annotations

from pathlib import Path

import pytest

from myosuite.core.fullbody_v2 import FullbodyV2SpecConfig, build_fullbody_v2_spec
from myosuite.core.fullbody_v2 import reference_data as rd
from myosuite.core.fullbody_v2 import strength_variants as sv
from myosuite.physics import elastic_muscle as em

pytest.importorskip("myo_sim")

pytestmark = pytest.mark.tier2


@pytest.fixture
def empty_refs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """``MYOSUITE_BIOMECH_REFS`` pointing at an empty directory."""
    monkeypatch.setenv(rd.ENV_VAR, str(tmp_path))
    return tmp_path


def test_lookup_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(rd.ENV_VAR, str(tmp_path))
    assert rd.biomech_refs_root() == tmp_path
    monkeypatch.delenv(rd.ENV_VAR)
    repo = Path(rd.__file__).resolve().parents[3]
    assert (repo / "pyproject.toml").is_file()
    assert rd.biomech_refs_root() == repo.parent / "biomech_refs"


def test_missing_file_error_names_file_variable_and_note(empty_refs: Path) -> None:
    name = "opensim_muscle_params_mobl_arms.csv"
    with pytest.raises(rd.MissingReferenceDataError) as err:
        rd.data_file(name)
    msg = str(err.value)
    assert name in msg and rd.ENV_VAR in msg and rd.README in msg
    assert isinstance(err.value, FileNotFoundError)
    assert (Path(rd.__file__).resolve().parents[3] / rd.README).is_file()


def test_locations_match_the_package() -> None:
    """Package tables ship with the package; external ones do not."""
    for name, where in rd.DATA_FILE_LOCATIONS.items():
        assert (rd.PACKAGE_DATA_DIR / name).is_file() == (where == "package"), name


@pytest.mark.parametrize(
    "toggles",
    [
        {},
        {"enable_elastic_muscles": True},
        {"enable_neck": True, "enable_midfoot": True, "enable_fingers": True},
    ],
    ids=["default", "elastic_legs", "neck"],
)
def test_bodies_build_without_reference_data(empty_refs: Path, toggles: dict) -> None:
    model = em.compile_spec(build_fullbody_v2_spec(FullbodyV2SpecConfig(**toggles)))
    assert model.nu > 0
    assert not any(empty_refs.iterdir())


def test_strength_variants_expand_without_reference_data(empty_refs: Path) -> None:
    for name in ("ref_male_rigid", "ref_male_elastic"):
        cfg = sv.strength_variant(name)
        assert len(cfg.strength_factors) == 354
    neck = sv.strength_variant(
        "ref_male_rigid", FullbodyV2SpecConfig.rigid(enable_neck=True)
    )
    assert len(neck.strength_factors) == 354 + 72
    assert sv.calibration_record(FullbodyV2SpecConfig())["base_config"][
        "enable_elastic_muscles"
    ]
