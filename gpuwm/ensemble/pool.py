"""Member pool folders and the pooled ensemble collector (EXPERIMENTAL).

A member pool (``gpuwm.member-pool.v1``) is one member's collector fields,
one NetCDF frame per valid time on the roster lattice, with the lattice's
coordinates and an index (``pool.json``).  gpuwm's regional members write it
from the ordinary collector's own diagnostic packs (``[ensemble] member_pool``),
so a pooled frame holds the very words the run's own products reduced;
gpuwm-hex members write the same format onto the regional lattice, masked
(NaN) outside their 3 km core.

:func:`collect` (``gpuwm ensemble-products --members LIST.json``) draws one
set of ensemble products and maps from any list of pool folders, from either
engine and from earlier runs, through the same reduction and renderer the
run's own collector uses (:class:`gpuwm.ensemble.batch_product_output.NativeDiagnosticSpool`).
Frames are matched by valid time, so an earlier run's member is re-indexed by
its lag (a run from C-6 supplies its hours 6-54 as the product's 0-48), and
its totals since its own start (rain, snow, freezing rain:
:data:`CUMULATIVE_FIELDS`) are counted from the product's start: its total at
the product's start is subtracted at every later hour.  A cell where any member is not finite (a hex member
outside its core) is masked in the aggregate, as the collector's own
non-finite policy already does.  A per-engine mean-bias table may be
subtracted before reduction; it is off unless named.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import threading

import numpy as np

POOL_SCHEMA = "gpuwm.member-pool.v1"
FRAME_CONTRACT = "gpuwm-ensemble-member-pool-frame.v1"
RECEIPT_SCHEMA = "gpuwm.pooled-products.v1"
_LOCK = threading.Lock()
#: Pool fields that are totals since the member's own start.
CUMULATIVE_FIELDS = ("rain_total", "rain_liquid_total", "freezing_rain_total", "ice_pellets_total",
                     "snow_10to1_total", "snow_kuchera_total", "snow_liquid_total", "snow_model_total",
                     "snow_nbm_total", "snow_depth_change")
#: Totals that cannot fall: a re-based value below zero is float round-off and is held at zero.
_NONNEGATIVE = frozenset(CUMULATIVE_FIELDS) - {"snow_depth_change"}


def _sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lattice_sha256(latitude, longitude):
    lat = np.ascontiguousarray(latitude, dtype=np.float32)
    lon = np.ascontiguousarray(longitude, dtype=np.float32)
    return hashlib.sha256(lat.tobytes() + lon.tobytes()).hexdigest()


def _token(valid):
    return str(valid).replace(":", "-").replace("/", "-").replace(" ", "_")


def write_member_frames(pool_root, fields, *, member_ids, valid_time, requests, latitude, longitude,
                        domain="d01", engine="regional"):
    """Write each member's slice of a diagnostic pack as its own pool frame."""
    from gpuwm.io.classic_product import ClassicProduct
    pool_root = Path(pool_root)
    units = {request.field: request.units for request in requests}
    lattice = lattice_sha256(latitude, longitude)
    shape = tuple(np.asarray(latitude).shape)
    with _LOCK:
        for position, member in enumerate(member_ids):
            directory = pool_root / f"{int(member):03d}"
            directory.mkdir(parents=True, exist_ok=True)
            index_path = directory / "pool.json"
            index = (json.loads(index_path.read_text(encoding="utf-8")) if index_path.is_file() else None)
            if index is None:
                coordinates = directory / "coordinates.nc"
                with ClassicProduct(coordinates) as writer:
                    writer.createDimension("south_north", shape[0])
                    writer.createDimension("west_east", shape[1])
                    for name, values in (("XLAT", latitude), ("XLONG", longitude)):
                        writer.createVariable(name, "float32", ("south_north", "west_east"))[:] = np.asarray(values, np.float32)
                index = {"schema": POOL_SCHEMA, "member_index": int(member), "engine": engine, "domain": domain,
                         "shape": list(shape), "lattice_sha256": lattice,
                         "coordinates": {"path": "coordinates.nc", "sha256": _sha256(coordinates)},
                         "units": {}, "frames": []}
            elif index["lattice_sha256"] != lattice:
                raise ValueError(f"member {member}'s pool already holds another lattice")
            path = directory / f"frame_{_token(valid_time)}.nc"
            pending = path.with_suffix(".nc.pending")
            with ClassicProduct(pending) as writer:
                writer.createDimension("south_north", shape[0])
                writer.createDimension("west_east", shape[1])
                writer.setncattr("member_pool_contract", FRAME_CONTRACT)
                writer.setncattr("valid_time", str(valid_time))
                writer.setncattr("member_index", int(member))
                for name, array in fields.items():
                    variable = writer.createVariable(name, "float32", ("south_north", "west_east"))
                    variable.units = units.get(name, "")
                    variable[:] = np.asarray(array[position], dtype=np.float32)
            pending.replace(path)
            index["units"].update({name: units.get(name, "") for name in fields})
            index["frames"] = [row for row in index["frames"] if row["valid_time"] != str(valid_time)]
            index["frames"].append({"valid_time": str(valid_time), "path": path.name, "sha256": _sha256(path),
                                    "fields": sorted(fields)})
            index["frames"].sort(key=lambda row: row["valid_time"])
            temporary = index_path.with_suffix(".json.pending")
            temporary.write_text(json.dumps(index, indent=1) + "\n", encoding="utf-8")
            temporary.replace(index_path)


def _parse_valid(text):
    for pattern in ("%Y-%m-%d_%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(str(text)[:19], pattern).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    raise ValueError(f"pool frame valid time {text!r} is not a timestamp")


class MemberPool:
    """One pool folder, its index and frames checked on read."""

    def __init__(self, path, *, identity=None, engine=None, lag_hours=0):
        path = Path(path)
        if (path / "pool").is_dir():
            record_path = path / "roster-member.json"
            self.record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else {}
            path = path / "pool"
        else:
            self.record = {}
        self.path = path.resolve()
        self.index = json.loads((self.path / "pool.json").read_text(encoding="utf-8"))
        if self.index.get("schema") != POOL_SCHEMA:
            raise ValueError(f"{self.path} is not a {POOL_SCHEMA} folder")
        self.identity = identity or self.record.get("row") or f"member-{self.index['member_index']:03d}"
        self.engine = engine or self.record.get("engine") or self.index.get("engine", "regional")
        self.lag_hours = int(lag_hours)
        self.frames = {_parse_valid(row["valid_time"]): row for row in self.index["frames"]}

    def run_start(self, product_start=None):
        """When this member's own run began: its record's ``run_start``, else the product start less its lag."""
        stamp = self.record.get("run_start")
        if stamp:
            return datetime.strptime(str(stamp)[:13], "%Y-%m-%dT%H").replace(tzinfo=timezone.utc)
        if product_start is not None:
            return product_start - timedelta(hours=self.lag_hours)
        return None

    @property
    def lattice(self):
        return self.index["lattice_sha256"]

    def coordinates(self):
        import netCDF4
        path = self.path / self.index["coordinates"]["path"]
        if _sha256(path) != self.index["coordinates"]["sha256"]:
            raise ValueError(f"{path} differs from its pool index")
        from gpuwm.io.netcdf_serialization import netcdf4_session
        with netcdf4_session(), netCDF4.Dataset(path) as data:
            return np.asarray(data["XLAT"][:], np.float32), np.asarray(data["XLONG"][:], np.float32)

    def read(self, valid, names):
        import netCDF4
        row = self.frames[valid]
        path = self.path / row["path"]
        if _sha256(path) != row["sha256"]:
            raise ValueError(f"{path} differs from its pool index")
        from gpuwm.io.netcdf_serialization import netcdf4_session
        with netcdf4_session(), netCDF4.Dataset(path) as data:
            data.set_auto_mask(False)
            return {name: np.asarray(data[name][:], dtype=np.float32) for name in names}


def rebase_totals(values, base):
    """``values`` with each total since the member's start counted from the product's start instead."""
    out = dict(values)
    for name, plane in values.items():
        if name in base:
            shifted = plane.astype(np.float64) - base[name].astype(np.float64)
            if name in _NONNEGATIVE:
                shifted = np.maximum(shifted, 0.0)
            out[name] = shifted.astype(np.float32)
    return out


def load_members(path):
    """``LIST.json``: a list of member folders or ``{pool, id, engine, lagHours}`` objects."""
    path = Path(path)
    document = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(document, dict):
        document = document.get("members")
    if not isinstance(document, list) or not document:
        raise ValueError(f"{path} needs a list of member pool folders")
    members = []
    for item in document:
        if isinstance(item, str):
            item = {"pool": item}
        folder = Path(item["pool"])
        if not folder.is_absolute():
            folder = path.parent / folder
        members.append(MemberPool(folder, identity=item.get("id"), engine=item.get("engine"),
                                  lag_hours=item.get("lagHours", 0)))
    names = [member.identity for member in members]
    if len(set(names)) != len(names):
        raise ValueError(f"the member list repeats a member: {names}")
    return members


def collect(members, out, *, start=None, hours=None, renderer=None, bias=None, render_products=None,
            source_label=None, log=print, origin=None, only=None, experimental=False):
    """Draw the pooled ensemble products for ``members`` into ``out``; returns the receipt.

    ``origin`` is the product's start, from which totals are counted (default ``start``): an hour drawn alone
    (``start`` = that hour, ``hours`` = 0) still counts an earlier member's rain from the product's start.

    ``only`` (valid times): draw just those hours of the window, every one of which every member must hold, into an
    ``out`` that may already hold earlier hours drawn the same way (its spool is resumed, an hour already complete
    there is kept, and the receipt's frames are merged). THE BREAKAGE THIS PREVENTS (an 8-card storm-scale cycle, 11 Dec
    2026): the card-group route rendered all 49 pooled hours one after another after the last member ended, 713 s for
    eight (608 s for sixteen with free CPUs at home) inside the time the run is told to take; drawn hour by hour while the
    members step, only the last hour is left at the end.
    """
    from gpuwm import rustwx
    from gpuwm.ensemble.batch_product_output import NativeDiagnosticSpool
    from gpuwm.ensemble.batch_products import PRODUCT_THRESHOLDS, default_product_requests
    if not members:
        raise ValueError("the pooled collector needs at least one member")
    lattices = {member.lattice for member in members}
    if len(lattices) != 1:
        raise ValueError("pooled members must share one lattice: " + ", ".join(
            f"{m.identity} {m.lattice[:12]}" for m in members))
    latitude, longitude = members[0].coordinates()
    renderer = renderer or rustwx.find_renderer()
    if renderer is None:
        raise RuntimeError(rustwx.renderer_remedy())
    valids = sorted(set.intersection(*(set(member.frames) for member in members)))
    if start is not None:
        end = start + timedelta(hours=int(hours)) if hours is not None else None
        valids = [v for v in valids if v >= start and (end is None or v <= end)]
        missing = []
        if hours is not None:
            for h in range(int(hours) + 1):
                moment = start + timedelta(hours=h)
                lacking = [m.identity for m in members if moment not in m.frames]
                if lacking:
                    missing.append({"valid_time": moment.isoformat(), "members": lacking})
    else:
        missing = []
    if only is not None:
        wanted = sorted(set(only))
        lacking = [f"{moment:%Y-%m-%dT%H}Z" for moment in wanted if moment not in valids]
        if lacking:
            raise ValueError("not every member holds " + ", ".join(lacking) + " inside the product window")
        valids = wanted
    if not valids:
        raise ValueError("the members share no valid time")
    # experimental: the winter types too (the `experimental` products keyword); the default set otherwise.
    requests, unavailable = default_product_requests(PRODUCT_THRESHOLDS, experimental=experimental)
    requests = tuple(requests)
    names = {r.field for r in requests}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    # A member that began before the product's start counts its totals from the product's start.
    origin = origin if origin is not None else start if start is not None else valids[0]
    spool = NativeDiagnosticSpool(out, members=len(members), requests=requests, latitude=latitude,
                                  longitude=longitude, renderer=renderer, domain="d01",
                                  member_order=tuple(range(len(members))),
                                  resume=only is not None and (out / "d01" / "ensemble-manifest.json").is_file(),
                                  # The words in the maps' source slot (the run's own collector takes them from
                                  # the job); None keeps the renderer's stamp.
                                  source_label=source_label,
                                  # The totals count from the product's start: their maps name the period from it.
                                  totals_since=origin)
    bias = bias or {}
    baselines, rebased = {}, []
    for member in members:
        began = member.run_start(origin)
        if began is not None and began < origin:
            if origin not in member.frames:
                raise ValueError(f"member {member.identity} began at {began:%Y-%m-%dT%H}Z and has no frame at the "
                                 f"product's start {origin:%Y-%m-%dT%H}Z to count its totals from")
            have = [name for name in CUMULATIVE_FIELDS if name in member.frames[origin]["fields"]]
            baselines[member.identity] = member.read(origin, have)
            rebased.append({"id": member.identity, "run_start": began.isoformat(), "fields": have})
    frames = []
    for valid in valids:
        if only is not None and (spool.frames.get(valid.strftime("%Y-%m-%d_%H:%M:%S")) or {}).get("status") == "complete":
            log(f"pool: {valid:%Y-%m-%d_%H:%M:%S} already drawn; kept")
            continue
        # The fields every member supplied at this valid time, as the run's own collector draws a frame
        # (a 1 h rain total has no frame at the start; a 3 h one from the third hour).
        available = sorted(name for name in names if all(name in member.frames[valid]["fields"] for member in members))
        stacks = {name: [] for name in available}
        for member in members:
            values = member.read(valid, available)
            if member.identity in baselines:
                values = rebase_totals(values, baselines[member.identity])
            for name in available:
                plane = values[name]
                offset = (bias.get(member.engine) or {}).get(name)
                if offset is not None:
                    plane = (plane.astype(np.float64) - float(offset)).astype(np.float32)
                stacks[name].append(plane)
        fields = {name: np.ascontiguousarray(np.stack(planes)) for name, planes in stacks.items()}
        label = valid.strftime("%Y-%m-%d_%H:%M:%S")
        spool.submit(fields, member_ids=tuple(range(len(members))), valid_time=label,
                     unavailable_fields=tuple(sorted(names - set(available))), array_module=np)
        kwargs = {} if render_products is None else {"render_products": tuple(render_products)}
        result = spool.finish(label, available_bytes=0, **kwargs)
        frames.append({"valid_time": valid.isoformat(), "fields": available,
                       "products": len(result.get("products") or []), "maps": len(result.get("maps") or []),
                       "member_leads_hours": {m.identity: None if m.record.get("cycle") is None else int(
                           (valid - datetime.strptime(m.record["cycle"], "%Y-%m-%dT%H").replace(
                               tzinfo=timezone.utc)).total_seconds() // 3600) for m in members}})
        log(f"pool: {label} {len(members)} members, {len(available)} fields, "
            f"{frames[-1]['maps']} maps")
    receipt = {"schema": RECEIPT_SCHEMA, "members": [
        {"id": m.identity, "engine": m.engine, "lag_hours": m.lag_hours, "pool": str(m.path),
         "pool_index_sha256": _sha256(m.path / "pool.json"), "record": m.record or None} for m in members],
        "lattice_sha256": next(iter(lattices)), "frames": frames, "missing": missing,
        "bias_removed": bias or None,
        "accumulations": {"from": origin.isoformat(), "rule": "totals since the product's start: a member from an "
                          "earlier start has its total at the product's start subtracted", "rebased": rebased}, "masking": "a cell where any member is not finite is masked in the aggregate",
        "reduction": "gpuwm NativeDiagnosticSpool (the run collector's own reduction and Rust renderer)"}
    # The spool's manifest is written by a thread; it is whole on disk before the receipt, so the next call (the next
    # hour, in this process or another) resumes every hour drawn here.
    spool.flush_manifest()
    earlier = out / "pooled-products.json"
    if only is not None and earlier.is_file():
        # Hours drawn by earlier calls stay in the receipt; an hour drawn again replaces its row.
        rows = {row["valid_time"]: row for row in json.loads(earlier.read_text(encoding="utf-8")).get("frames") or []}
        rows.update({row["valid_time"]: row for row in frames})
        receipt["frames"] = [rows[key] for key in sorted(rows)]
    (out / "pooled-products.json").write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    return receipt


def build_parser():
    """Parser selected by the --members form of ensemble-products."""
    import argparse
    parser = argparse.ArgumentParser(prog="gpuwm ensemble-products",
                                     description="EXPERIMENTAL: one set of ensemble products and maps from member "
                                                 "pool folders of any engine and of earlier runs")
    parser.add_argument("--members", type=Path, required=True, metavar="LIST.json",
                        help="member pool folders: a JSON list of folders or {pool, id, engine, lagHours}")
    parser.add_argument("--lattice", type=Path, default=None, metavar="ROSTER.json",
                        help="the roster: its cycle and hours bound the product window")
    parser.add_argument("--out", type=Path, required=True, metavar="DIR", help="folder for pooled output")
    parser.add_argument("--remove-engine-bias", type=Path, default=None, metavar="BIAS.json",
                        help="subtract {engine: {field: offset}} from each engine's members (off by default)")
    parser.add_argument("--renderer", type=Path, default=None, help="renderer executable for the pooled maps")
    parser.add_argument("--source-label", default=None, metavar="WORDS",
                        help="the words in the maps' source slot, for example the members' starts and edges")
    parser.add_argument("--hour", action="append", default=None, metavar="VALID",
                        help="draw only this valid time (repeatable; 2026-11-18T09:00:00) into --out, beside the hours "
                             "from earlier calls. Totals still count from the product's start")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    start = hours = None
    if args.lattice is not None:
        from gpuwm.ensemble import roster as R
        roster = R.load(args.lattice)
        start, hours = roster.cycle, roster.hours
    bias = None
    if args.remove_engine_bias is not None:
        bias = json.loads(args.remove_engine_bias.read_text(encoding="utf-8"))
    try:
        only = None if args.hour is None else [_parse_valid(text) for text in args.hour]
        receipt = collect(load_members(args.members), args.out, start=start, hours=hours,
                          renderer=args.renderer, bias=bias, source_label=args.source_label, only=only)
    except ValueError as error:
        print(f"gpuwm ensemble-products: {error}")
        return 2
    print(f"gpuwm ensemble-products: {len(receipt['frames'])} frames from {len(receipt['members'])} members "
          f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
