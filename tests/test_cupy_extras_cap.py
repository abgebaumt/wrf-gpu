"""The GPU extras keep CuPy below 14.3.

THE BREAKAGE THIS PREVENTS (17 Dec 2026): CuPy 14.3.0 reached PyPI and removed the private
``cupy.cuda.compiler._get_cupy_cache_key``.  gpuwm calls it for its compiler identity and to rebuild the cache key
under which a kernel's image sits in the first-run packs (gpuwm/kernel_aot.py, gpuwm/kernel_plan.py,
gpuwm/nvrtc_ptx_cache.py).  With the extras at ``>=14.0`` a fresh ``pip install gpuwm[gpu-cu12]`` or ``[gpu-cu13]``
took 14.3.0 and failed at the first GPU call; 14.3's per-source cache key would also miss every shipped image.
Retire this test, and the cap, when gpuwm keys its images the 14.3 way.
"""
from __future__ import annotations

import tomllib
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]


def _extra(name: str) -> list[Requirement]:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return [Requirement(text) for text in data["project"]["optional-dependencies"][name]]


def test_both_cuda_extras_take_cupy_14_2_and_refuse_14_3():
    for extra, package in (("gpu-cu12", "cupy-cuda12x"), ("gpu-cu13", "cupy-cuda13x")):
        cupy = [req for req in _extra(extra) if req.name == package]
        assert cupy, (extra, "declares no CuPy")
        spec = cupy[0].specifier
        for req in cupy[1:]:
            spec &= req.specifier
        assert spec.contains("14.2.0"), (extra, str(spec))
        assert not spec.contains("14.3.0"), (extra, str(spec))
        assert not spec.contains("13.6.0"), (extra, str(spec))


def test_the_gpu_alias_follows_the_cuda12_extra():
    assert [str(req) for req in _extra("gpu")] == ["gpuwm[gpu-cu12]"]
