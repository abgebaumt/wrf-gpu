"""Only dfi_opt = 1 is supported: 2 and 3 are refused where a run is configured.

The breakage these prevent: a DDFI or TDFI start (dfi_opt = 2 or 3) was
accepted, its inputs fetched and prepared, and the run stopped about a minute
in, when the filter's backward pass had gone to not-a-number.  TDFI did so on
both real 3 km cases it was tried on (rrfs-ens-hi Hawaii, HRRR Ohio).

Every configuration door loads through config.validate_run_config, so the
refusal is there, and the WRF namelist importer names its own line.  The
commands are driven here as a user types them, past a stand-in for the card
check, which comes first.  No card, no network, no source data.
"""

from __future__ import annotations

import copy
import re

import pytest

from gpuwm import dfi_control

NAMES = {2: "DDFI", 3: "TDFI"}
WINDOW = {1: "dfi_fwdstop_seconds = 600\n",
          2: "dfi_bckstop_seconds = -600\ndfi_fwdstop_seconds = 600\n",
          3: "dfi_bckstop_seconds = -1200\ndfi_fwdstop_seconds = 600\n"}


def _says_what_fails_and_what_works(text, selector):
    text = " ".join(str(text).split())
    assert f"dfi_opt = {selector} ({NAMES[selector]}) is not supported" in text
    assert "backward integration that goes to not-a-number" in text
    assert "dfi_opt = 1 (DFL) works" in text


def _config(tmp_path, selector):
    from gpuwm import cyclone_setup

    text, _exp = cyclone_setup.configuration_text(
        cycle="2026091112", point=(16.38581807563628, -123.76623740203063), hours=6)
    # The emitter may quote the table's name.
    text, found = re.subn(r'(?m)^\["?shared"?\]$',
                          lambda header: f"{header[0]}\ndfi_opt = {selector}\n" + WINDOW[selector], text)
    assert found == 1
    path = tmp_path / "case.toml"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("selector", [2, 3])
def test_the_configuration_door_refuses_and_names_what_works(tmp_path, selector):
    from gpuwm.experiment import load_experiment

    with pytest.raises(ValueError) as refused:
        load_experiment(_config(tmp_path, selector))
    _says_what_fails_and_what_works(refused.value, selector)


def test_dfi_opt_1_loads_at_the_same_door(tmp_path):
    """The control: the same file with the supported filter is accepted."""
    from gpuwm.experiment import load_experiment

    assert load_experiment(_config(tmp_path, 1)).root.run.dfi_opt == 1


@pytest.mark.parametrize("selector", [2, 3])
@pytest.mark.parametrize("command", [
    ["go"], ["go", "--dry-run"], ["go", "--prepare-only"], ["run"], ["check"]],
    ids=lambda c: " ".join(c))
def test_each_command_refuses_before_it_fetches_or_writes(
        tmp_path, monkeypatch, capsys, command, selector):
    from gpuwm import cli, forecast_gpu

    monkeypatch.setattr(forecast_gpu, "forecast_gpu_gap", lambda *a, **k: None)
    monkeypatch.setenv("GPUWM_FETCH_STORE", "off")
    monkeypatch.chdir(tmp_path)
    config, out, data = _config(tmp_path, selector), tmp_path / "out", tmp_path / "data"
    argv = [command[0], str(config), *command[1:]]
    if command[0] != "check":
        argv += ["--outdir", str(out)]
    if command[0] == "go":
        argv += ["--data-dir", str(data)]
    try:
        code = cli.main(argv)
    except SystemExit as stop:
        code = stop.code
    said = capsys.readouterr()
    assert code not in (0, None), said.out + said.err
    _says_what_fails_and_what_works(said.out + said.err, selector)
    assert not out.exists() and not data.exists()


@pytest.mark.parametrize("selector", [2, 3])
def test_the_hrrr_route_configuration_refuses(selector):
    from gpuwm.experiment import build_experiment
    from test_hrrr_configured_physics import _native_tables

    raw, _target = _native_tables()
    raw["shared"].update(dfi_opt=selector, dfi_bckstop_seconds=-600, dfi_fwdstop_seconds=600)
    with pytest.raises(ValueError) as refused:
        build_experiment(copy.deepcopy(raw), source="HRRR route control")
    _says_what_fails_and_what_works(refused.value, selector)


@pytest.mark.parametrize("selector", [2, 3])
def test_the_namelist_door_refuses_and_names_the_line(tmp_path, selector):
    """What gpuwm run --met-em, --wrfinput and import-namelist read."""
    from gpuwm.namelist_import import NamelistRefusal
    from test_namelist_door_rule import INPUT_TEXT, _import

    window = ("dfi_bckstop_year=1999, dfi_bckstop_month=5, dfi_bckstop_day=3, "
              "dfi_bckstop_hour=11, dfi_bckstop_minute=58,\n dfi_fwdstop_year=1999, "
              "dfi_fwdstop_month=5, dfi_fwdstop_day=3, dfi_fwdstop_hour=12, dfi_fwdstop_minute=2,")
    with pytest.raises(NamelistRefusal) as refused:
        _import(tmp_path, INPUT_TEXT + f"&dfi_control\n dfi_opt = {selector},\n {window}\n/\n")
    assert "&dfi_control dfi_opt" in str(refused.value)
    _says_what_fails_and_what_works(refused.value, selector)


def test_a_namelist_restart_does_not_ask_for_the_filter_again():
    assert dfi_control.import_dfi({"dfi_control": {"dfi_opt": [3]},
                                   "time_control": {"restart": [True]}}, error=None) == {}


def test_the_registry_says_what_runs_and_keeps_preparations_usable():
    """The row says only 0 and 1 run, in a field no preparation is bound to.

    Shortening the row's list moved the physics identity: every preparation
    3.0.15 made, filter or not, would have been refused as changed.
    """
    from gpuwm import physics_registry as registry

    document = copy.deepcopy(dict(registry.physics_registry()))
    row = document["parameters"]["dfi_opt"]
    assert row["enum"] == [0, 1, 2, 3]
    assert "Only 0 (off) and 1 (DFL) run" in row["warnings"][0]
    now = registry.registry_physics_parts(document)
    del row["warnings"]
    assert registry.registry_physics_parts(document) == now
    row["enum"] = [0, 1]
    moved = registry.registry_physics_parts(document)
    assert [part for part in now if now[part] != moved[part]] == ["parameters.dfi_opt"]
