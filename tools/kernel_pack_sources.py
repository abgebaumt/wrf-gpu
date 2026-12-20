#!/usr/bin/env python3
"""Prove that every kernel image the wheels ship is one this source tree can still ask for, and drop the ones it cannot.

A pack row holds the digest of the source its image was built from, not the text.  The loader compares that digest with
the source a run composes; when they differ the run compiles, and nothing is said about the row.  THE BREAKAGE (3.0.17
and 3.0.18, counted 19 Dec 2026): 506 of the 2,270 rows of the 13.4.92 compiler pack and 16 of the 236 rows of the CUDA
12 pack matched no source of the tree.  UDM, RCON, ISHMAEL, Deng, GRIMS and several Noah forms had images in the wheel
and compiled at every first run all the same.  The rebuild steps dropped a row only when its digest was on a list of
known old sources, so a source nobody had listed stayed.

This works the other way round: a row stays only with a proof.  ``tools/kernel_pack_sources.json`` names, for each source
digest the shipped packs hold, the call in this tree that composes that source (:data:`COMPOSERS`), in the arithmetic mode
it is composed in (:data:`MODES`).  The check runs every call again, on the CPU, with CuPy's compiler door replaced by a
recorder, and compares digests.  Two kinds of source are not whole texts of ours: a CuPy elementwise or reduction kernel
wraps our operation in CuPy's code (the call returns the kernel object and the proof is the digest of its name and
operation), and CuPy's own kernels (their names start with ``cupy_``, read from the image) change with CuPy, not here.

    python tools/kernel_pack_sources.py --check                       # what tests/test_kernel_pack_sources.py runs
    python tools/kernel_pack_sources.py --prune                       # rewrite the shipped packs without the stale rows
    python tools/kernel_pack_sources.py --write [--recordings ...]    # find the calls again after packs are rebuilt

``--write`` finds calls among the loaders' own variants (:func:`candidates`).  A source no candidate makes is reported,
never recorded: add its loader to :data:`COMPOSERS` and :func:`candidates`.  ``--recordings`` (GPUWM_AOT_RECORD catalogs)
gives it the texts of the elementwise kernels.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
LEDGER = Path(__file__).resolve().with_suffix(".json")
SCHEMA = "gpuwm-kernel-pack-sources-v1"

#: The process settings a source is composed under.  ``door`` is a forecast started by ``gpuwm go`` or ``gpuwm run``.
MODES = {
    "door": {"GPUWM_WRF_EXACT": "0", "GPUWM_NUMERICS": "fast", "GPUWM_FAST_DEFAULTS": "1"},
    "fast": {"GPUWM_WRF_EXACT": "0", "GPUWM_NUMERICS": "fast"},
    "strict": {"GPUWM_WRF_EXACT": "1", "GPUWM_NUMERICS": "strict", "GPUWM_WRF_GLIBC": "2.39"},
    "strict-2.43": {"GPUWM_WRF_EXACT": "1", "GPUWM_NUMERICS": "strict", "GPUWM_WRF_GLIBC": "2.43"},
}


def digest(text) -> str:
    return hashlib.sha256(text if isinstance(text, bytes) else text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------------------------------------------------
# Composing a source on the CPU (inside one process per mode).

class _Request(BaseException):
    """Carries the source out of a loader at the moment it asks the compiler."""

    def __init__(self, source):
        self.source = source.decode("utf-8") if isinstance(source, bytes) else source


def _record_compiler_requests():
    """Every way a loader reaches NVRTC raises :class:`_Request` in place of compiling; no device is opened."""
    import cupy
    from cupy.cuda import compiler
    sys.path.insert(0, str(ROOT))

    class Device:
        id = 0
        attributes = {"ComputeCapability": "120"}
        compute_capability = "120"

        def __init__(self, *_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    def raw_module(code=None, *_args, **keywords):
        raise _Request(code if code is not None else keywords.get("code"))

    def compile_source(source, *_args, **_keywords):
        raise _Request(source)

    cupy.cuda.Device, cupy.cuda.runtime.getDevice = Device, lambda: 0
    cupy.RawModule, cupy.RawKernel = raw_module, raw_module
    cupy.ElementwiseKernel, cupy.ReductionKernel = ElementwiseText, ReductionText
    for holder in (compiler, importlib.import_module("gpuwm.nvrtc_ptx_cache")):
        for name in ("_compile_with_cache_cuda", "compile_using_nvrtc", "_compile_using_nvrtc_no_warning",
                     "compile_program"):
            if hasattr(holder, name):
                setattr(holder, name, compile_source)


class KernelText:
    """The name and code of ours that one ``cupy.ElementwiseKernel`` or ``cupy.ReductionKernel`` was given."""

    built = None  # the last one: a factory may hand back a wrapper around it

    def __init__(self, *arguments, **keywords):
        KernelText.built = self
        given = dict(zip(self.NAMES, arguments), **keywords)
        self.name = given.get("name", "")
        self.parts = [str(given[key]) for key in self.CODE if given.get(key)]
        self.text = "\n".join([self.name, *self.parts])
        self.inputs = [item.split()[-1] for item in given.get("in_params", "").split(",") if item.strip()]

    def made(self, source) -> bool:
        """Whether CuPy built ``source`` from this kernel: its entry is named for it and holds our code."""
        return bool(re.search(rf"\bvoid\s+{re.escape(self.name)}\s*\(", source)) and all(
            part in source for part in self.parts)


class ElementwiseText(KernelText):
    NAMES = ("in_params", "out_params", "operation", "name")
    CODE = ("preamble", "operation")


class ReductionText(KernelText):
    NAMES = ("in_params", "out_params", "map_expr", "reduce_expr", "post_map_expr", "identity", "name")
    CODE = ("preamble", "map_expr", "reduce_expr")

    def made(self, source) -> bool:
        if super().made(source):
            return True
        # CuPy's two-pass form: <name>_pass1 maps and reduces with the inputs renamed in0, in1 ...; _pass2 only reduces.
        entry = re.search(rf"\bvoid\s+{re.escape(self.name)}_pass([12])\s*\(", source)
        if entry is None:
            return False
        *_, mapped, reduced = self.parts
        for index, name in enumerate(self.inputs):
            mapped = re.sub(rf"\b{name}\b", f"in{index}", mapped)
        return f"return {reduced};" in source and (entry[1] == "2" or mapped in source)


def _core(name):
    return importlib.import_module("gpuwm.core." + name)


def _pairs(defines):
    return tuple((key, value) for key, value in defines)


def _kernels(loader):
    def call(name, *defines):
        function = getattr(_core("kernels"), loader)
        return function(name, *(_pairs(item) for item in defines))
    return call


def _no_ftz(name, defines):
    return importlib.import_module("gpuwm.core.kernels.no_ftz").load_module_no_ftz(name, _pairs(defines))


def _joined_acoustic(mapped, frame, sumflux, *shape):
    """``shape``: (nz, ny, nx) of a domain with map factors (gpuwm.core.acoustic specialises the column entry)."""
    fusion, kernel_shape = _core("acoustic_fusion"), _core("kernel_shape")
    unit = fusion.joined_unit(fusion.acoustic_source(), mapped, frame, sumflux, ("-std=c++17", "-arch=sm_120"))[0]
    return kernel_shape.specialize_source(
        "acoustic", unit, kernel_shape.shape_defines("acoustic", "advance_w_phi_msf", shape),
        functions=(fusion.COLUMN_ENTRY,)) if shape else unit


def _thompson_aerosol_f32(unit):
    return _core("thompson_f32").rewrite_aerosol_source(unit, _core("kernels")._KDIR)


def _factory(module, function, *arguments):
    """A source assembler, a module loader or a CuPy kernel factory of its own module, past its result cache."""
    target = getattr(importlib.import_module("gpuwm." + module), function)
    while hasattr(target, "__wrapped__"):
        target = target.__wrapped__
    KernelText.built = None
    result = target(*(tuple(item) if isinstance(item, list) else item for item in arguments))
    return KernelText.built or result


_CHECK_UNITS: dict = {}


def _rounding_check():
    if not _CHECK_UNITS:
        sys.path.insert(0, str(ROOT))
        from tools import cuda_rounding_check as check
        _CHECK_UNITS["composed"] = {unit.key: unit.source for unit in check.composed_units(ROOT)}
        _CHECK_UNITS["sites"] = check.inventory(ROOT)["compile_sites"]
    return _CHECK_UNITS


def _literal(file, entry):
    """The kernel source written out in ``file`` that defines ``entry`` (no line number: an edit above it moves nothing)."""
    for site in _rounding_check()["sites"]:
        if site["file"] == file and re.search(rf"\bvoid\s+{entry}\s*\(", site.get("source") or ""):
            return site["source"]
    raise KeyError(f"{file} writes out no kernel {entry}")


def _literal_kernel(file, name):
    """The elementwise kernel ``name`` written out in ``file``."""
    for site in _rounding_check()["sites"]:
        values = site.get("elementwise")
        if site["file"] == file and values and values["name"] == name:
            return ElementwiseText(values["in_params"], values["out_params"], values["operation"], name,
                                   preamble=values["preamble"])
    raise KeyError(f"{file} writes out no elementwise kernel {name}")


#: name in the ledger -> the loader or assembler it runs.  ``call`` is for a factory or assembler of its own module,
#: ``composed`` for a unit tools/cuda_rounding_check.py assembles as its launcher does.
COMPOSERS = {
    "module": _kernels("load_module"),
    "unflushed": _kernels("load_module_unflushed"),
    "text": _kernels("module_source"),
    "defines": _kernels("load_module_int_defines"),
    "diffusion": _kernels("_load_diffusion_module"),
    "no_ftz": _no_ftz,
    "joined_acoustic": _joined_acoustic,
    "thompson_aerosol_f32": _thompson_aerosol_f32,
    "ruc": lambda nzs, soilprop, snow: _core("ruc_tier").ruc_kernel_source(nzs, soilprop, snow),
    "ruc_fused": lambda nzs, soilprop, snow: _core("ruc_tier").ruc_fused_source(nzs, soilprop=soilprop, snow=snow),
    "noahmp": lambda unit, preamble: _core("noahmp_kernel_sources").translation_unit_source(unit, preamble=preamble),
    "call": _factory,
    "composed": lambda key: _rounding_check()["composed"][key],
    "literal": _literal,
    "literal_kernel": _literal_kernel,
}


_COMPOSED: dict = {}


def compose(call):
    """:func:`_compose` once per call: a module's own kernel cache answers a second time without building it."""
    key = json.dumps(call)
    if key not in _COMPOSED:
        _COMPOSED[key] = _compose(call)
    return _COMPOSED[key]


def _compose(call):
    """The source text ``call`` hands NVRTC; for a CuPy kernel object, its name and our code (:class:`KernelText`)."""
    composer, *arguments = call
    try:
        result = COMPOSERS[composer](*arguments)
    except _Request as request:
        return request.source
    if isinstance(result, tuple):
        result = result[0]
    result = getattr(result, "text", result)
    if not isinstance(result, str):
        raise TypeError(f"{composer} gave {type(result).__name__}, not a source")
    return result


def evaluate(calls) -> list:
    """``sha256`` of each composed source (or a reason it does not compose), in this process's mode."""
    _record_compiler_requests()
    _load_everything()
    out = []
    for call in calls:
        try:
            out.append(digest(compose(call)))
        except Exception as error:  # noqa: BLE001 - a call the tree no longer answers proves nothing
            out.append(f"{type(error).__name__}: {str(error)[:160]}")
    return out


def _load_everything():
    """A loader's cached twin must not answer from an earlier call: run each loader's plain function."""
    kernels = _core("kernels")
    for name in ("load_module", "load_module_unflushed", "load_module_int_defines", "_load_diffusion_module"):
        function = getattr(kernels, name)
        while hasattr(function, "__wrapped__"):
            function = function.__wrapped__
        setattr(kernels, name, function)


def in_mode(mode, action, payload):
    """Run ``--evaluate`` or ``--search`` in a process of its own with ``mode``'s settings and no card."""
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith("GPUWM_") or key in ("GPUWM_OFFLINE",)}
    environment.update(MODES[mode], CUDA_VISIBLE_DEVICES="", GPUWM_AOT="off", PYTHONDONTWRITEBYTECODE="1",
                       PYTHONPATH=os.pathsep.join(str(path) for path in (
                           ROOT, ROOT / "gpuwm-kernels", ROOT / "gpuwm-kernels-startup")))
    done = subprocess.run([sys.executable, str(Path(__file__).resolve()), action], input=json.dumps(payload),
                          capture_output=True, text=True, env=environment, cwd=ROOT)
    if done.returncode:
        raise RuntimeError(f"{action} in mode {mode} failed:\n{done.stderr[-2000:]}")
    return json.loads(done.stdout.splitlines()[-1])


# --------------------------------------------------------------------------------------------------------------------
# The shipped rows and their proofs.

def shipped_packs() -> list[Path]:
    """Every pack file in the two kernels companions."""
    folders = (ROOT / "gpuwm-kernels" / "gpuwm_kernels" / "data",
               ROOT / "gpuwm-kernels-startup" / "gpuwm_kernels_startup" / "data")
    return sorted(path for folder in folders for path in
                  (*folder.glob("kernel-pack-*.json"), *folder.glob("kernel-packs/*.json.xz")))


def read_rows(path):
    from gpuwm.kernel_pack import compiler_of, read
    identity = compiler_of(path)
    return identity, read(path, identity)


def kernel_names(image: bytes) -> set[str]:
    """Entry names in a cubin: its ``.text.<name>`` sections."""
    return {name.decode("ascii", "replace") for name in re.findall(rb"\.text\.([A-Za-z_]\w*)", image)}


def image_holders(packs) -> dict:
    """``{image digest: a row that holds it}`` over ``{path: rows}``: a row may name its image by digest alone
    (gpuwm.kernel_pack.SHARED_IMAGE), the bytes being those of another shipped pack's row."""
    from gpuwm.kernel_pack import holds_image
    return {row["cubin_sha256"]: row for rows in packs.values() for row in rows if holds_image(row)}


def unheld_rows(packs, whole=()) -> dict:
    """``{path: [rows naming an image that no pack loaded beside them holds]}``: each of those compiles.  The packs of one
    compiler are loaded together, but a run loads the wheel's first-run pack or the release's whole one (``whole``), so
    only a first-run pack's own rows read its images."""
    from gpuwm.kernel_pack import binding_digest, holds_image
    own = {path: {row["cubin_sha256"] for row in rows if holds_image(row)} for path, rows in packs.items()}
    compiler = {path: binding_digest(read_rows(path)[0]) for path in packs}
    beside: dict = {}
    for path, images in own.items():
        if path not in whole and not path.name.startswith("firstrun-"):
            beside.setdefault(compiler[path], set()).update(images)
    return {path: [row for row in rows if row["cubin_sha256"] not in own[path]
                   and row["cubin_sha256"] not in beside.get(compiler[path], ())] for path, rows in packs.items()}


def cupy_own(rows, holders) -> set[str]:
    """The source digests whose image holds only CuPy's own kernels.  One image of each source is read."""
    from gpuwm.kernel_pack import image
    found, seen = set(), set()
    for row in rows:
        source, holder = row["source_sha256"], holders.get(row.get("cubin_sha256"))
        if source in seen or holder is None:
            continue
        seen.add(source)
        names = kernel_names(image(holder))
        if names and all(name.startswith("cupy_") for name in names):
            found.add(source)
    return found


def proven(ledger) -> tuple[set[str], list[str]]:
    """The source digests whose call still composes them, and a line for each that does not."""
    from concurrent.futures import ThreadPoolExecutor
    by_mode = {}
    for source, proof in ledger["sources"].items():
        by_mode.setdefault(proof["mode"], []).append((source, proof))
    with ThreadPoolExecutor(len(by_mode) or 1) as pool:
        answers = dict(zip(by_mode, pool.map(
            lambda mode: in_mode(mode, "--evaluate", [proof["call"] for _, proof in by_mode[mode]]), by_mode)))
    good, changed = set(), []
    for mode, entries in by_mode.items():
        for (source, proof), answer in zip(entries, answers[mode]):
            if answer == proof.get("kernel", source):
                good.add(source)
            else:
                changed.append(f"{source[:12]} {mode} {json.dumps(proof['call'])} now composes {answer[:80]}")
    return good, changed


def stale_rows(ledger=None):
    """``{pack: [rows whose source nothing in this tree composes]}`` and the ledger's own changed entries."""
    ledger = ledger or json.loads(LEDGER.read_text(encoding="utf-8"))
    good, changed = proven(ledger)
    held = {path: read_rows(path)[1] for path in shipped_packs()}
    unproven = {path: [row for row in rows if row["source_sha256"] not in good] for path, rows in held.items()}
    own = cupy_own([row for rows in unproven.values() for row in rows], image_holders(held))
    return {path: [row for row in rows if row["source_sha256"] not in own] for path, rows in unproven.items()}, changed


def save_ledger(sources):
    document = {"schema": SCHEMA, "sources": dict(sorted(sources.items()))}
    LEDGER.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def describe(stale) -> list[str]:
    import collections
    lines = []
    for path, rows in stale.items():
        counts = collections.Counter((row["source_sha256"][:12], (row.get("compile_request") or {}).get("filename", ""))
                                     for row in rows)
        lines += [f"{path.name}: {count} rows of source {source} {name}".rstrip()
                  for (source, name), count in sorted(counts.items())]
    return lines


def prune(stale, whole=()) -> dict:
    """Rewrite the packs of ``{path: stale rows}`` without those rows, each in the form it had; ``{path: rows dropped}``.

    The packs of ``whole`` (a release's whole first-run packs) lose the same sources; the ledger does not cover their
    others.  Where only a dropped row held the image of a row that stays, the row that stays takes the bytes over (the
    13.4.92 first-run pack's YSU rows read theirs from compiler-pack rows of an older ``ysu.cu`` with the same image)."""
    from concurrent.futures import ThreadPoolExecutor
    from gpuwm.kernel_pack import _IMAGE_FIELDS, GROUPED_SCHEMA, SHARED_IMAGE, _load, alone, write
    from tools.build_firstrun_pack import DOOR_MANIFEST, request_key
    held = {path: read_rows(path)[1] for path in [*stale, *whole]}
    holders = image_holders(held)
    dropped = {path: {row["source_sha256"] for row in rows} for path, rows in stale.items()}
    dropped.update(dict.fromkeys(whole, set().union(*dropped.values())))
    kept = {path: [row for row in rows if row["source_sha256"] not in dropped[path]] for path, rows in held.items()}
    doors = {request_key(request) for compiler in json.loads(DOOR_MANIFEST.read_text(encoding="utf-8"))["compilers"].values()
             for request in compiler["requests"]}
    changed = {}
    for path, unheld in unheld_rows(kept, whole).items():
        missing = {row["cubin_sha256"] for row in unheld}
        if missing - set(holders):
            raise SystemExit(f"{path}: {len(missing - set(holders))} images its rows name are in none of these packs; "
                             "build those rows again (tools/build_firstrun_pack.py)")
        wanted = {name: alone(holders[name]) for name in missing}
        rows = [{**{key: value for key, value in row.items() if key != SHARED_IMAGE},
                 **{key: value for key, value in wanted[row["cubin_sha256"]].items() if key in _IMAGE_FIELDS}}
                if row["cubin_sha256"] in wanted else row for row in kept[path]]
        if wanted or len(rows) != len(held[path]):
            changed[path] = rows
    with ThreadPoolExecutor(4) as pool:     # compressing releases the interpreter lock
        list(pool.map(lambda path: write(path, read_rows(path)[0], changed[path],
                                         grouped=_load(path).get("schema") == GROUPED_SCHEMA,
                                         first=lambda row: request_key(row) in doors), changed))
    return {path: len(held[path]) - len(rows) for path, rows in changed.items()}


# --------------------------------------------------------------------------------------------------------------------
# Finding the calls.

#: (nz, ny, nx) of the domains the packs' images were specialised to: recorded first runs, examples and start columns.
GRIDS = ((49, 160, 200), (49, 380, 518), (49, 150, 150), (49, 16, 16), (49, 48, 60), (49, 64, 64), (49, 316, 424),
         (34, 60, 73), (34, 16, 16), (20, 24, 24), (28, 61, 74), (50, 151, 151), (50, 150, 150), (39, 48, 48))


def candidates():
    """Every call worth trying: the loaders' plain units, their define tiers, shapes and composed forms."""
    kernels, shape = _core("kernels"), _core("kernel_shape")
    from gpuwm.ingest.lateral_bc import relaxation_shapes
    units = {path.stem for path in kernels._KDIR.glob("*.cu")}
    for value in vars(kernels).values():
        if isinstance(value, (set, frozenset, tuple, list, dict)):
            units |= {item for item in value if isinstance(item, str) and item.isidentifier() and item.islower()}
    for unit in sorted(units):
        for composer in ("module", "unflushed", "text"):
            yield [composer, unit]
        if unit in kernels._DIFFUSION_MODULES:
            yield ["diffusion", unit, []]

    def tier(unit, defines):
        defines = [list(item) for item in defines]
        yield ["defines", unit, defines]
        if unit in kernels._DIFFUSION_MODULES:
            yield ["diffusion", unit, defines]

    one = lambda *names: tuple((name, 1) for name in names)
    advection = [(), *(((("GPUWM_HORDER", order),)) for order in (2, 3, 4, 6)), one("GPUWM_WENO_MOM"), one("GPUWM_NO_HADV"),
                 one("GPUWM_NO_HADV", "GPUWM_THETA_OFFSET"), one("GPUWM_ADVECTION_RECIPROCAL"),
                 tuple(_core("advection").TIME_REVERSED_TIER)]
    mynn = [()]
    for name in ("MYNN_GSD41", "MYNN_FAST_MATH", "MYNN_BOULAC_DOWN_SIGN", "MYNN_COLUMN_MASS", "MYNN_FILL_HEAT_ONCE"):
        mynn += [held + one(name) for held in mynn]
    bases = {"advection": [a + b for a in advection for b in (advection if a else [()]) if a != b or not a],
             "acoustic": [(), (("WPHI_MAX_LEV", 256),), (("WPHI_MAX_LEV", 512),)],
             "diff_opt1": [(), one("GPUWM_SMAG_INDEX32")], "mynn_pbl": mynn, "mynn_dmp_sibling": mynn, "mynn_pbl_v61": mynn,
             "mynn_surface": [(), one("MYNN_SFCLAY_GSL_WRF39")]}
    # A domain's columns run whole or in equal pieces with a shorter last one (gpuwm.core.mynn_pbl_scratch).
    chunks = {256} | {ny * nx for _, ny, nx in GRIDS}
    for count, pieces in itertools.product(sorted(chunks - {256}), range(2, 9)):
        piece = -(-count // pieces)
        chunks |= {piece, count - (pieces - 1) * piece}
    chunks = sorted(count for count in chunks if count > 0)
    for unit, functions in shape.FUNCTIONS.items():
        shapes = set()
        for nz, ny, nx in GRIDS:
            shapes |= set(relaxation_shapes(nz, ny, nx)) if unit == "lbc_state" else {(nz, ny, nx)}
        if unit == "mynn_surface":
            shapes = {(1, 1, count) for count in chunks}
        elif unit.startswith("mynn_"):
            shapes = {(nz, 1, count) for nz in (49, 34) for count in chunks}
        for base in bases.get(unit, [()]):
            yield from tier(unit, base)
            for item in sorted(shapes):
                yield from tier(unit, base + shape.shape_defines(unit, functions[0], item))
    for unit in ("pd_advection", "smag2d", "diff6", "diff_opt1"):
        for base in (*advection, one("GPUWM_USE_THETA_M"), one("GPUWM_SMAG_INDEX32")):
            yield from tier(unit, base)
    columns = {"udm": "UDM_COLUMN_KMAX", "rcon": "RCON_COLUMN_KMAX", "thompson_column": "THOMPSON_COLUMN_KMAX",
               "wsm3": "WSM3_KMAX", "wsm5": "WSM5_KMAX", "wsm6": "WSM6_KMAX", "wdm5": "WDM5_KMAX", "wdm6": "WDM6_KMAX",
               "lin": "LIN_KMAX", "refl": "REFL_KMAX", "wsm6_refl": "REFL_KMAX", "wdm6_refl": "REFL_KMAX"}
    levels = sorted({64, 128, 256} | {nz + extra for nz, _, _ in GRIDS for extra in (0, 1)})
    for unit, name in columns.items():
        surface = one(name.split("_")[0] + "_PLM_SURFACE")
        yield from tier(unit, surface)
        for count in levels:
            for extra in ((), surface, one("WDM_HAIL"), one("WDM_HAIL", "WDM7_POSITIVE_RAIN_TRANSPORT")):
                yield from tier(unit, ((name, count),) + extra)
    yield from tier("sfclay", one("SFCLAY_DX2D"))
    for unit in ("mskf", "mskf_aerosol_replay"):
        for defines in ([], [["GPUWM_MSKF_NO_AEROSOL", 1]]):
            yield ["no_ftz", unit, defines]
    for flags in itertools.product((True, False), repeat=3):
        yield ["joined_acoustic", *flags]
        for grid in GRIDS if flags[0] else ():
            yield ["joined_acoustic", *flags, *grid]
    for path in sorted(kernels._KDIR.glob("thompson_aerosol_*.cu")):
        yield ["thompson_aerosol_f32", path.stem]
        yield from tier(path.stem, one("THOMPSON_AA_WRF39"))
    units = _rounding_check()
    for key in units["composed"]:
        yield ["composed", key]
    for site in units["sites"]:
        for entry in re.findall(r"__global__\s+void\s+(\w+)", site.get("source") or "")[:1]:
            yield ["literal", site["file"], entry]
    for nzs, soilprop, snow in itertools.product((9, 6), ("wrf_45", "wrf_461"), ("wrf_45", "wrf_461")):
        yield ["ruc", nzs, soilprop, snow]
        yield ["ruc_fused", nzs, soilprop, snow]
    for unit, preamble in itertools.product(sorted(_core("noahmp_kernel_sources").NOAHMP_TRANSLATION_UNITS), (True, False)):
        yield ["noahmp", unit, preamble]
    for count in (64, 128, 256):
        yield ["call", "core.udm", "module_source", count]
    for unit in ("UNIT", "F32_UNIT"):
        yield ["call", "core.thompson_fast_pow", "unit_source", getattr(_core("thompson_fast_pow"), unit)]
    for module, function in (("core.gfl_873b414", "cuda_source"), ("core.p3_device", "p3_module"),
                             ("core.p3_device", "p3_source"), ("core.p3_device", "p3_reflectivity_source"),
                             ("core.rrtmg_lw", "_gpu_source"), ("core.rrtmg_lw", "_gpu_module"),
                             ("core.cumulus_clock", "_advance_kernel"), ("core.cumulus_clock", "_clear_kernel"),
                             ("core.ishmael", "module")):
        yield ["call", module, function]
    strict = importlib.import_module("gpuwm.numerics").is_strict()
    for module, function, arguments in (("hydro.troute_mc", "_module", (0, strict)),
                                        ("hydro.routed_init", "replay_source", (strict,)),
                                        ("hydro.reservoirs", "compile_unit", (strict,)),
                                        ("hydro.runoff", "compile_unit", (strict,)),
                                        ("hydro.noahowp.coupling", "compile_unit", (strict,))):
        yield ["call", module, function, *arguments]
    predicates = _core("mynn_pbl_gpu")._VALIDATION_PREDICATES
    for predicate, count in itertools.product(predicates, range(1, 65)):
        yield ["call", "core.mynn_pbl_gpu", "_validation_batch_kernel", predicate, count]
        if predicate == next(iter(predicates)):
            yield ["call", "core.ruc_gpu", "_validation_scan_kernel", count]


def search(targets) -> dict:
    """``{source digest: call}`` for the ``targets`` this process's mode composes, and what each elementwise kernel is."""
    _record_compiler_requests()
    _load_everything()
    found, wanted = {}, set(targets["sources"])
    for call in candidates():
        if not wanted - set(found):
            break
        try:
            source = digest(_compose(call))
        except Exception:  # noqa: BLE001 - not a variant this unit has
            continue
        if source in wanted:
            found.setdefault(source, {"call": call})
    kernels = list(elementwise_kernels())
    for source, text in targets["texts"].items():
        for call, kernel in kernels if source not in found else ():
            if kernel.made(text):
                found[source] = {"call": call, "kernel": digest(kernel.text)}
                break
    return found


def elementwise_kernels():
    """``(call, KernelText)`` of the elementwise and reduction kernels a forecast builds."""
    choices = lambda count: [list(flags) for flags in itertools.product((False, True), repeat=count)]
    factories = {("core.dycore", "_omega_column_kernel"): choices(1), ("core.dycore", "_couple_momentum_kernel"): choices(2),
                 ("core.moist", "_update_scalar_kernel"): choices(4), ("core.moist", "_pd_fold_kernel"): [[1], [2], [3]],
                 ("core.microphysics", "_mp_zero_out_kernel"): [["floor_zero"], ["floor_zero_wrf"], ["zero_below"]],
                 ("core.physics", "_phy_prep_mass_kernel"): [[["qv", "qc", "qr", "qi", "qs", "qg"]]],
                 ("core.physics", "_phy_prep_column_kernel"): [[]], ("core.mynn_pbl_gpu", "_nonpositive"): [[]],
                 ("core.mynn_pbl_gpu", "_nonfinite"): [[]], ("core.mynn_pbl_gpu", "_nonzero"): [[]]}
    for (module, function), arguments in factories.items():
        for given in arguments:
            kernel = _factory(module, function, *given)
            if isinstance(kernel, KernelText):
                yield ["call", module, function, *given], kernel
    for site in _rounding_check()["sites"]:
        if site.get("elementwise"):
            name = site["elementwise"]["name"]
            yield ["literal_kernel", site["file"], name], _literal_kernel(site["file"], name)


def recorded_texts(recordings, wanted) -> dict:
    from gpuwm.kernel_pack import compiler_of, read
    texts = {}
    for path in recordings:
        if Path(path).name.endswith("texts.json"):  # {digest: text}, already extracted
            document = json.loads(Path(path).read_text(encoding="utf-8"))
            texts.update({key: value for key, value in document.items() if key in wanted})
            continue
        for entry in read(path, compiler_of(path)):
            source = digest(entry["source"])
            if source in wanted:
                texts.setdefault(source, entry["source"])
    return texts


def write_ledger(recordings):
    from concurrent.futures import ThreadPoolExecutor
    held, sources = {path: read_rows(path)[1] for path in shipped_packs()}, {}
    for path, rows in held.items():
        for row in rows:
            sources.setdefault(row["source_sha256"], path.name)
    own = cupy_own([row for rows in held.values() for row in rows], image_holders(held))
    wanted = set(sources) - own
    texts, proofs = recorded_texts(recordings, wanted), {}
    with ThreadPoolExecutor(len(MODES)) as pool:
        for mode, found in zip(MODES, pool.map(lambda mode: in_mode(mode, "--search", {"sources": sorted(wanted),
                                                                                      "texts": texts}), MODES)):
            for source, proof in found.items():
                proofs.setdefault(source, {"mode": mode, **proof})
    save_ledger(proofs)
    return {"sources": len(sources), "cupy_own": len(own), "proven": len(proofs),
            "without_a_call": sorted(f"{source[:12]} in {sources[source][:24]}" for source in wanted - set(proofs))}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ("check", "prune", "write", "evaluate", "search"):
        action.add_argument("--" + name, action="store_true", help=argparse.SUPPRESS if name in ("evaluate", "search")
                            else {"check": "report stale rows; exit 1 if there is one",
                                  "prune": "rewrite the shipped packs, and the ledger, without the stale rows",
                                  "write": "find each shipped source's call and write the ledger"}[name])
    parser.add_argument("--recordings", nargs="*", default=[], help="GPUWM_AOT_RECORD catalogs (with --write)")
    parser.add_argument("--pack", type=Path, nargs="*", default=[],
                        help="the release's whole first-run packs: --prune takes the same sources out of them, and both "
                             "look for rows whose image no pack loaded beside them holds")
    args = parser.parse_args(argv)
    if args.evaluate or args.search:
        answer = (evaluate if args.evaluate else search)(json.load(sys.stdin))
        print("\n" + json.dumps(answer))
        return 0
    sys.path.insert(0, str(ROOT))
    if args.write:
        print(json.dumps(write_ledger(args.recordings), indent=1))
        return 0
    stale, changed = stale_rows()
    print("\n".join([*changed, *describe(stale)]) or "every shipped kernel row is composed by this tree")
    if args.prune:
        for path, count in prune(stale, args.pack).items():
            print(f"{path.name}: {count} rows dropped, {path.stat().st_size:,} bytes")
        # A source no pack holds any more needs no call; left in, its changed call would fail the check for good.
        held = {row["source_sha256"] for path in shipped_packs() for row in read_rows(path)[1]}
        sources = json.loads(LEDGER.read_text(encoding="utf-8"))["sources"]
        save_ledger({source: proof for source, proof in sources.items() if source in held})
        return 0
    unheld = {path: rows for path, rows in unheld_rows(
        {path: read_rows(path)[1] for path in [*stale, *args.pack]}, args.pack).items() if rows}
    for path, rows in unheld.items():
        print(f"{path.name}: {len(rows)} rows name an image that no pack loaded beside them holds")
    return 1 if any(stale.values()) or changed or unheld else 0


if __name__ == "__main__":
    raise SystemExit(main())
