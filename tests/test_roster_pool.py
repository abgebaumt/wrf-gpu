"""Member pool folders and the pooled collector: frames per member, lattice refusal, lag by valid time, bias rows."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.ensemble import pool as P

LAT = np.linspace(25.0, 33.0, 6)[:, None] * np.ones((1, 7))
LON = np.linspace(-85.0, -75.0, 7)[None, :] * np.ones((6, 1))
REQUESTS = (SimpleNamespace(field="temperature2", units="K"), SimpleNamespace(field="refl", units="dBZ"))


def _write(root, member_ids, start, hours, *, offset=0.0, lat=LAT, engine="regional"):
    for hour in range(hours + 1):
        valid = (start + timedelta(hours=hour)).strftime("%Y-%m-%d_%H:%M:%S")
        fields = {"temperature2": np.stack([np.full(LAT.shape, 280.0 + m + hour + offset, np.float32)
                                            for m in range(len(member_ids))]),
                  "refl": np.stack([np.full(LAT.shape, 10.0 * m, np.float32) for m in range(len(member_ids))])}
        P.write_member_frames(root, fields, member_ids=member_ids, valid_time=valid, requests=REQUESTS,
                              latitude=lat, longitude=LON, engine=engine)


def test_each_member_gets_its_own_frames_and_index(tmp_path):
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    _write(tmp_path / "pool", (0, 1, 2), start, 2)
    index = json.loads((tmp_path / "pool" / "001" / "pool.json").read_text())
    assert index["schema"] == P.POOL_SCHEMA and index["member_index"] == 1
    assert [row["valid_time"] for row in index["frames"]] == [
        "2026-10-15_12:00:00", "2026-10-15_13:00:00", "2026-10-15_14:00:00"]
    member = P.MemberPool(tmp_path / "pool" / "002")
    values = member.read(start + timedelta(hours=1), ["temperature2", "refl"])
    assert float(values["temperature2"][0, 0]) == 283.0 and float(values["refl"][0, 0]) == 20.0
    lat, lon = member.coordinates()
    assert np.array_equal(lat, LAT.astype(np.float32))
    assert index["lattice_sha256"] == P.lattice_sha256(LAT, LON)


def test_a_changed_frame_is_refused(tmp_path):
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    _write(tmp_path / "pool", (0,), start, 0)
    frame = next((tmp_path / "pool" / "000").glob("frame_*.nc"))
    data = bytearray(frame.read_bytes())
    data[len(data) // 2] ^= 0xFF
    frame.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="differs from its pool index"):
        P.MemberPool(tmp_path / "pool" / "000").read(start, ["temperature2"])


def test_the_member_list_reads_folders_with_records_and_refuses_repeats(tmp_path):
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    _write(tmp_path / "run" / "member-pool", (0, 1), start, 1)
    for index, row in ((0, "m5"), (1, "m6")):
        folder = tmp_path / "run" / "members" / row
        folder.mkdir(parents=True)
        (tmp_path / "run" / "member-pool" / f"{index:03d}").rename(folder / "pool")
        (folder / "roster-member.json").write_text(json.dumps({"row": row, "engine": "regional",
                                                                "cycle": "2026-10-15T12"}))
    listing = tmp_path / "list.json"
    listing.write_text(json.dumps(["run/members/m5", {"pool": "run/members/m6", "lagHours": 0}]))
    members = P.load_members(listing)
    assert [m.identity for m in members] == ["m5", "m6"] and members[0].engine == "regional"
    listing.write_text(json.dumps(["run/members/m5", "run/members/m5"]))
    with pytest.raises(ValueError, match="repeats a member"):
        P.load_members(listing)


def test_pooled_members_on_two_lattices_are_refused(tmp_path):
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    _write(tmp_path / "a", (0,), start, 0)
    _write(tmp_path / "b", (0,), start, 0, lat=LAT + 0.5)
    members = [P.MemberPool(tmp_path / "a" / "000", identity="a"), P.MemberPool(tmp_path / "b" / "000", identity="b")]
    with pytest.raises(ValueError, match="share one lattice"):
        P.collect(members, tmp_path / "out", renderer=tmp_path / "no-renderer")


def _renderer():
    from gpuwm import rustwx
    try:
        found = rustwx.find_renderer()
        if found is not None:
            rustwx.require_ensemble_diagnostic_reducer(found)
        return found
    except Exception:  # noqa: BLE001 - a renderer-less install skips the drawing test
        return None


@pytest.mark.skipif(_renderer() is None, reason="needs the Rust renderer with the ensemble diagnostic reducer")
def test_an_earlier_runs_member_joins_by_valid_time_and_engine_bias_is_removed_only_when_named(tmp_path):
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    _write(tmp_path / "now", (0, 1), start, 2)
    _write(tmp_path / "earlier", (0,), start - timedelta(hours=6), 8, offset=1.0, engine="hex")
    members = [P.MemberPool(tmp_path / "now" / "000", identity="m5"),
               P.MemberPool(tmp_path / "now" / "001", identity="m6"),
               P.MemberPool(tmp_path / "earlier" / "000", identity="m8", engine="hex", lag_hours=6)]
    receipt = P.collect(members, tmp_path / "out", start=start, hours=2, renderer=_renderer(),
                        render_products=("mean",))
    assert [frame["valid_time"] for frame in receipt["frames"]] == [
        (start + timedelta(hours=h)).isoformat() for h in range(3)]
    import netCDF4
    products = sorted((tmp_path / "out" / "d01" / "ensemble" / "products").glob("ensemble_*.nc"))
    with netCDF4.Dataset(products[1]) as data:
        names = [name for name in data.variables if "temperature2" in name and "mean" in name]
        mean = float(np.asarray(data[names[0]][:]).ravel()[0])
    # hour 1: members 281, 282 and the earlier run's hour 7 (280 + 0 + 7 + 1)
    assert mean == pytest.approx((281.0 + 282.0 + 288.0) / 3, abs=1e-4)
    unbiased = P.collect(members, tmp_path / "out-bias", start=start, hours=2, renderer=_renderer(),
                         bias={"hex": {"temperature2": 6.0}}, render_products=("mean",))
    assert unbiased["bias_removed"] == {"hex": {"temperature2": 6.0}}
    products = sorted((tmp_path / "out-bias" / "d01" / "ensemble" / "products").glob("ensemble_*.nc"))
    with netCDF4.Dataset(products[1]) as data:
        mean = float(np.asarray(data[names[0]][:]).ravel()[0])
    assert mean == pytest.approx((281.0 + 282.0 + 282.0) / 3, abs=1e-4)


def test_an_hour_not_every_member_holds_is_refused_by_name(tmp_path):
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    _write(tmp_path / "a", (0,), start, 2)
    _write(tmp_path / "b", (0,), start, 1)
    members = [P.MemberPool(tmp_path / "a" / "000", identity="a"), P.MemberPool(tmp_path / "b" / "000", identity="b")]
    with pytest.raises(ValueError, match=r"not every member holds 2026-10-15T14Z"):
        P.collect(members, tmp_path / "out", start=start, hours=2, renderer=tmp_path / "no-renderer",
                  only=[start + timedelta(hours=2)])


@pytest.mark.skipif(_renderer() is None, reason="needs the Rust renderer with the ensemble diagnostic reducer")
def test_hours_drawn_one_call_at_a_time_match_one_call_over_all(tmp_path):
    """The card-group route draws each pooled hour as the members reach it (--hour): the hours, totals from the product
    start (an earlier run's member re-based) and receipt are those of one call over the window; a drawn hour is kept."""
    start = datetime(2026, 10, 15, 12, tzinfo=timezone.utc)
    _write(tmp_path / "now", (0, 1), start, 2)
    _write(tmp_path / "earlier", (0,), start - timedelta(hours=6), 8, offset=1.0)
    members = lambda: [P.MemberPool(tmp_path / "now" / "000", identity="m5"),  # noqa: E731
                       P.MemberPool(tmp_path / "now" / "001", identity="m6"),
                       P.MemberPool(tmp_path / "earlier" / "000", identity="m8", lag_hours=6)]
    whole = P.collect(members(), tmp_path / "whole", start=start, hours=2, renderer=_renderer(), render_products=("mean",))
    lines = []
    for hours in ([1], [0], [1, 2]):
        part = P.collect(members(), tmp_path / "hourly", start=start, hours=2, renderer=_renderer(),
                         render_products=("mean",), only=[start + timedelta(hours=h) for h in hours], log=lines.append)
    assert part["frames"] == whole["frames"] and part["accumulations"] == whole["accumulations"]
    assert any("already drawn; kept" in line for line in lines)
    import netCDF4
    a = sorted((tmp_path / "whole" / "d01" / "ensemble" / "products").glob("ensemble_*.nc"))
    b = sorted((tmp_path / "hourly" / "d01" / "ensemble" / "products").glob("ensemble_*.nc"))
    assert [p.name for p in a] == [p.name for p in b]
    for x, y in zip(a, b):
        with netCDF4.Dataset(x) as d1, netCDF4.Dataset(y) as d2:
            for name in d1.variables:
                assert np.array_equal(np.asarray(d1[name][:]), np.asarray(d2[name][:]), equal_nan=True), name
