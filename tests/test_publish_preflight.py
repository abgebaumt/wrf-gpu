"""Refusals stop public writes, including when storage grows during the CI wait."""
import json
from types import SimpleNamespace

import pytest

from gpuwm import geog_assets
from tools.release import publish_preflight as preflight


def _mirror_tree(skip=(), corrupt=(), in_git=()):
    """The tree listing of a mirror that holds every mirror pin, less skip, with corrupt's bytes wrong (by path
    stem or row name); in_git's files are kept in git, so the listing gives a git blob id and no LFS entry."""
    tree = [{"type": "file", "path": "README.md", "size": 10}]
    for pin in geog_assets.mirror_pins():
        names = {pin.name, pin.path.split("/")[-1].split(".")[0]}
        if names & set(skip):
            continue
        sha = "0" * 64 if names & set(corrupt) else pin.archive_sha256
        if names & set(in_git):
            tree.append({"type": "file", "path": pin.path, "size": pin.archive_bytes, "oid": "1" * 40})
            continue
        tree.append({"type": "file", "path": pin.path, "size": pin.archive_bytes,
                     "lfs": {"oid": sha, "size": pin.archive_bytes}})
    return tree


def test_missing_rehearsal_stops_before_pypi_access(tmp_path, monkeypatch):
    monkeypatch.setattr(preflight.pypi_capacity, "fetch_project", lambda p: pytest.fail("network attempted"))
    monkeypatch.setattr(preflight, "fetch_mirror_tree", lambda repo: pytest.fail("network attempted"))
    with pytest.raises(OSError):
        preflight.check(tmp_path, tmp_path, tmp_path, "a" * 40)


def test_preflight_writes_capacity_receipt_only_after_rehearsal_validation(tmp_path, monkeypatch):
    events = []
    monkeypatch.setattr(preflight, "require_receipt", lambda *a: events.append("rehearsal"))
    monkeypatch.setattr(preflight, "fetch_mirror_tree", lambda repo: events.append("mirror") or _mirror_tree())
    monkeypatch.setattr(preflight.pypi_capacity, "check_packet", lambda *a, **kw: events.append("capacity"))
    preflight.check(tmp_path, tmp_path, tmp_path, "a" * 40)
    assert events == ["rehearsal", "mirror", "capacity"]
    receipt = json.loads((tmp_path / "evidence/geog-mirror.json").read_text())
    assert receipt["gaps"] == [] and receipt["checked"] > 0


@pytest.mark.parametrize("skip,corrupt,named", [
    (("landuse_30s",), (), "landuse_30s.tar.bz2: not on the mirror"),
    ((), ("orogwd_10m",), "orogwd_10m.tar.bz2: the mirror holds"),
    # The table rows too: QNWFA's only other source is NCAR (2026-12-18).
    (("QNWFA_QNIFA_SIGMA_MONTHLY",), (), "QNWFA_QNIFA_SIGMA_MONTHLY.dat: not on the mirror"),
    ((), ("CGLC_MODIS_LCZ",), "cglc_modis_lcz/CGLC_MODIS_LCZ.tif: the mirror holds"),
])
def test_a_pin_missing_from_the_mirror_stops_the_publish(tmp_path, monkeypatch, skip, corrupt, named):
    # THE BREAKAGE THIS PREVENTS: gpuwm 3.0.17 shipped six default archives the mirror never carried; when NCAR
    # refused connections on 2026-12-18 every fresh `gpuwm fetch-geog` stopped.
    monkeypatch.setattr(preflight, "require_receipt", lambda *a: None)
    monkeypatch.setattr(preflight, "fetch_mirror_tree", lambda repo: _mirror_tree(skip, corrupt))
    monkeypatch.setattr(preflight.pypi_capacity, "check_packet", lambda *a, **kw: pytest.fail("published past a gap"))
    with pytest.raises(preflight.MirrorGap, match=named):
        preflight.check(tmp_path, tmp_path, tmp_path, "a" * 40)
    assert named in "\n".join(json.loads((tmp_path / "evidence/geog-mirror.json").read_text())["gaps"])


@pytest.mark.parametrize("served_right", [True, False])
def test_a_pinned_file_kept_in_git_is_read_and_hashed(served_right):
    # THE BREAKAGE THIS PREVENTS: the live mirror keeps CCN_ACTIVATE.BIN (35 KB) in git, so its listing has no LFS
    # SHA-256; on 2026-12-18 the gate called it a gap and would have refused a release over a correct mirror.
    pin = {p.path: p for p in geog_assets.mirror_pins()}["CCN_ACTIVATE.BIN"]
    reads = []

    def read_file(path):
        reads.append(path)
        return pin.archive_bytes, pin.archive_sha256 if served_right else "0" * 64

    report = preflight.mirror_gaps(_mirror_tree(in_git=("CCN_ACTIVATE",)), read_file)
    assert reads == ["CCN_ACTIVATE.BIN"]
    if served_right:
        assert report["gaps"] == []
    else:
        assert report["gaps"] == [f"CCN_ACTIVATE.BIN: the mirror holds {pin.archive_bytes} B sha256 {'0' * 64}, "
                                  f"the pin is {pin.archive_bytes} B sha256 {pin.archive_sha256}"]


def test_held_and_produced_rows_are_not_asked_of_the_mirror():
    report = preflight.mirror_gaps(_mirror_tree())
    held = [a.dataset for a in geog_assets.GEOG_ARCHIVES if a.licence_hold or a.mirror_hold]
    assert held and report["gaps"] == []
    assert report["checked"] == len(_mirror_tree()) - 1


def test_every_table_row_that_names_the_mirror_is_a_mirror_pin():
    # A table row with a mirror URL is checked by the gate and republished by the publisher; a dead mirror URL
    # (the HRRR static file's, removed 2026-12-18) is not left in a table.
    pins = {pin.path: pin for pin in geog_assets.mirror_pins()}
    for name in ("QNWFA_QNIFA_SIGMA_MONTHLY.dat", "CCN_ACTIVATE.BIN", "qr_acr_qsV2.dat",
                 "thompson-wrf39-noaa-qr_acr_qs.dat", "cglc_modis_lcz/CGLC_MODIS_LCZ.tif"):
        assert name in pins, name
    assert "hrrr-conus-v4-hrrr_geo_em.d01.nc" not in pins
    assert pins["QNWFA_QNIFA_SIGMA_MONTHLY.dat"].archive_bytes == 225443520
