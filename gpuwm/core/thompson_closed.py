"""Closed mass limiting in Thompson (mp_physics 8, 28 and 38): on by default in fast numerics.

THE BREAKAGE.  WRF's Thompson bounds each process rate on its own (``prg_rcs`` at rain plus
snow, ``prr_rcs`` at rain, ``prs_rcs`` at snow, ``prg_rcg`` at rain, ...) and then rescales
only the members WRF lists for each species, so when a sink is cut its paired source is not:
a collection can put more graupel into a cell than it took from rain and snow.  Measured on
the 3.0.16 release (E1 1294b517d3, fast numerics, RTX 5090, 3 km 192 x 160 x 49, HRRR start
2025-05-19 18Z, 2 h): every call's column water budget (change of vapour and condensate plus
surface precipitation) created up to 0.87 kg m-2 in one call with mp_physics=28 and
0.72 kg m-2 with mp_physics=8; summed over the run, 446 and 606 kg m-2 column-calls of water
appeared from nothing, about 1.5 percent of the surface precipitation.  TEMPO's default
closed limiter on the same case stays below 1.3e-6 kg m-2.

WHAT THIS DOES.  Every source network bounds all of its mass sinks together: one factor per
process, applied to that process's mass and number rates alike, chosen so no species goes
below zero, and the new mixing ratios are the old ones plus exactly what the scaled processes
moved.  It also books one heat WRF leaves out: at or above 0 C cloud water collected by snow and
graupel (``prs_scw``, ``prg_gcw``) joins the frozen mass, and the temperature tendency now adds its
heat of fusion beside the melting it already took out.  The kernels are the ordinary ones with the
unified diffs in ``gpuwm/core/kernels/closed/`` applied in memory (each hunk at its own line, old
text checked), so the files themselves are unchanged.

THE SWITCH.  On in a fast-numerics process that entered one of ArWen's doors (``gpuwm``, the
prepared runners; :func:`gpuwm.core.regional_speed.arwen_door_scope`).  Off, without a word,
under strict numerics and ``GPUWM_WRF_EXACT=1``: those runs keep WRF's limiter word for word,
which is what the strict port promises.  The regional adjoint's tape does not change it: a
forecast recorded by the adjoint runs the limiter the same forecast runs without it, and the
adjoint differentiates that limiter (its closed twin, generated from this form by
tools/ad/regional/gen_thompson.py).  ``GPUWM_THOMPSON_CLOSED=0`` keeps WRF's limiter in a fast
run; ``=1`` asks for the closed limiter outside a door (refused under strict numerics and WRF-exact).
``GPUWM_THOMPSON_F32`` (experimental) composes its binary32 units from the ordinary files and
keeps WRF's limiter.
"""
from __future__ import annotations

import os
from pathlib import Path

ENV = "GPUWM_THOMPSON_CLOSED"
_DIR = Path(__file__).with_name("kernels") / "closed"
#: ordinary file name -> its diff in kernels/closed/
DIFF_UNITS = {
    "thompson.cu": "thompson.cu.diff",
    "thompson_aerosol_cold.cu": "thompson_aerosol_cold.cu.diff",
    "thompson_aerosol_warm.cu": "thompson_aerosol_warm.cu.diff",
    "thompson_aerosol_common.cuh": "thompson_aerosol_common.cuh.diff",
}


def enabled() -> bool:
    """Whether this process compiles Thompson with the closed limiter (see the module doc)."""
    from gpuwm.core import regional_speed
    raw = os.environ.get(ENV, "").strip()
    if raw == "0":
        return False
    if raw == "1":
        if regional_speed.wrf_exact_requested() or regional_speed._mode_now() == "strict":
            raise ValueError(f"{ENV}=1 is refused under strict numerics and WRF-exact: "
                             "those runs are WRF's Thompson word for word")
        return True
    if raw:
        raise ValueError(f"{ENV} takes 1 or 0, got {raw!r}")
    return door_fix_holds()


def door_fix_holds() -> bool:
    """Whether a fix that is on by default holds in this process, whatever is attached to it: the
    process entered an ArWen door (which marks it ``GPUWM_FAST_DEFAULTS``) under fast numerics, and
    is not strict or WRF-exact.  ``GPUWM_FAST_DEFAULTS=0`` turns the fast arithmetic off inside a door
    and leaves the fixes on.

    THE BREAKAGE THIS PREVENTS (3.0.16 cut, 15 Dec 2026): the closed limiter also asked whether the
    regional adjoint's tape was attached and kept WRF's limiter under it, so the forward the adjoint
    recorded was not the forecast the same run gives without it.  The adjoint's G1 gate compares the
    two across processes and failed for every Thompson case (storm32-radstep, 6 steps: 354,737 bytes
    differing).  The closed limiter now runs alike with and without the tape, and the adjoint
    differentiates it."""
    from gpuwm.core import regional_speed
    if not os.environ.get(regional_speed.FAST_DEFAULTS_ENV, "").strip():
        return False
    return not (regional_speed.wrf_exact_requested() or regional_speed._mode_now() == "strict")


def default_fix_holds() -> bool:
    """Whether a microphysics fix with no derivative in any adjoint holds in this process:
    :func:`door_fix_holds`, and not under an adjoint's tape or seams.  The transported ice number
    fix of TEMPO (gpuwm.core.microphysics) reads it; no adjoint differentiates that kernel."""
    from gpuwm.core import regional_speed
    return door_fix_holds() and not regional_speed._adjoint_attached()


def patched(file_name: str, source: str) -> str:
    """The closed form of ordinary ``file_name`` (``source`` unchanged for a file with no diff)."""
    diff_name = DIFF_UNITS.get(file_name)
    if diff_name is None:
        return source
    from gpuwm.core import micro_w30
    if file_name == "thompson_aerosol_cold.cu" and enabled() and micro_w30.enabled():
        # only mp_physics 28 and 38 compile this unit
        from gpuwm.core.regional_speed import note_not_read
        note_not_read(micro_w30.ENV, "Thompson 28 and 38 have no wave-30 rewrite beyond the closed limiter "
                                     "they run by default")
    return micro_w30.apply_unified_diff(source, (_DIR / diff_name).read_text(encoding="utf-8"),
                              label=file_name, directory="closed", switch=ENV)
