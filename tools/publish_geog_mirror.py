"""Stage and publish the WPS_GEOG mirror to Hugging Face.

The mirror (:data:`gpuwm.geog_assets.HF_MIRROR_REPO`) republishes,
**byte-for-byte**, every archive in :data:`gpuwm.geog_assets.GEOG_ARCHIVES`
whose row lists the mirror (``hf``) among its sources -- the NCAR WPS_GEOG
tarballs the static builders read, including the Noah-MP ``soilgrids``
archive -- so `gpuwm fetch-geog` gets CDN bandwidth while one pin table
covers both hosts.  A row that does not list ``hf`` carries the reason
(``licence_hold`` or ``mirror_hold``).  With ``--mesh-table`` it also
republishes the MPAS-Atmosphere mesh archives pinned in gpuwm-hex's
``global-runs.v1.json`` (under ``mpas_meshes/``), which `gpuwm-hex global`
reads from the mirror when NCAR cannot serve them.

A pinned archive with no row here is exactly how the mirror lagged the pin
table by a full archive for nine days in 2026-08; ``prepare`` refuses the
staging directory until every mirrored archive is present and verified.
This script is the only publication path:

    # 1. verify the staged tarballs against the packaged pins and
    #    generate MANIFEST.sha256 + README.md beside them (offline)
    python tools/publish_geog_mirror.py prepare --archives DIR \
        [--mesh-table global-runs.v1.json]

    # 2. one command, run by the repo owner with their own HF token
    #    (huggingface-cli login, or HF_TOKEN in the environment)
    python tools/publish_geog_mirror.py upload --archives DIR \
        [--mesh-table global-runs.v1.json]

    # 3. remove the held-out archives (licence_hold rows) an earlier
    #    snapshot carried, and rewrite README.md + MANIFEST.sha256 to
    #    what stays; dry run unless --apply
    python tools/publish_geog_mirror.py prune [--apply] [--mesh-table ...]

``prepare`` refuses any tarball whose bytes do not match the pins in
:mod:`gpuwm.geog_assets` (and, for a mesh, the gpuwm-hex table) -- the
mirror must never diverge from what the fetchers verify.  ``upload`` needs
``pip install 'gpuwm[publish]'`` and write access to the repo; uploads are
chunked LFS commits and a re-run resumes/no-ops files already present with
the same content.  ``[publish]`` is maintainer-only and deliberately
outside ``[all]``: nobody without write credentials on the dataset
repository can use it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from gpuwm.geog_assets import (  # noqa: E402
    GEOG_ARCHIVES as _ALL_ARCHIVES,
    HF_MIRROR_REPO,
    NCAR_BASE_URL,
    mirror_pins,
    sha256_file,
)

#: What the mirror carries: the downloaded tarballs whose row lists the
#: mirror.  A produced dataset has no tarball; a pin with a licence hold
#: (the FAO-UNESCO and BNU soil tiles, ISLSCP-I soiltemp_1deg) or a mirror
#: hold (the dust archives) is fetched from NCAR only and never
#: republished here.
GEOG_ARCHIVES = tuple(a for a in _ALL_ARCHIVES
                      if a.producer is None and a.filename
                      and "hf" in a.available_sources)

#: Pins the mirror does not republish, each with its reason.
NOT_MIRRORED = tuple(a for a in _ALL_ARCHIVES
                     if a.producer is None and a.filename
                     and "hf" not in a.available_sources)

#: The other pinned files gpuwm reads from the mirror: the table, pinned-file
#: and static-source rows whose URL is on it (gpuwm.geog_assets.mirror_pins).
TABLE_FILES = tuple(pin for pin in mirror_pins()
                    if pin.table != "geog_assets.GEOG_ARCHIVES")

MANIFEST_NAME = "MANIFEST.sha256"
README_NAME = "README.md"
MESH_DIR = "mpas_meshes"

#: Soil provenance shared by the table rows and the notices (gpuwm NOTICE,
#: docs/public/DATA.md).  SoilGrids is CC BY 4.0 and needs its credit on
#: every page that redistributes the archive; FAO's terms for the Soil Map
#: of the World are stated as found, not assumed.
_FAO = ("FAO-UNESCO Digital Soil Map of the World, \"(C) FAO/UNESCO, "
        "1995 All rights reserved worldwide\" (DSMW notes v3.6); not "
        "permissive and not carried by this mirror")
_SOILGRIDS = ("ISRIC -- World Soil Information, SoilGrids250m (Hengl "
              "et al. 2017, PLOS ONE 12(2): e0169748), from whose 2017 "
              "texture classes NCAR generated the tiles; CC BY 4.0 (ISRIC's "
              "terms for SoilGrids products since 2019), attribution "
              "required")
_NASA = "NASA data are free and open, with no restriction on reuse"
_USGS_PD = "U.S. public domain"
_NOAA_PD = "U.S. Government data, public domain"
_DUST = "not carried by this mirror (fetched from NCAR when named)"

#: dataset -> (contents, ultimate source and its terms).  The licence check
#: behind each line is recorded in the release notes of the mirror update
#: (2026-12-18); a line states the source as found, not assumed.
_PROVENANCE = {
    "topo_gmted2010_30s": (
        "30-arc-second terrain elevation",
        "USGS/NGA GMTED2010 (Danielson & Gesch 2011, USGS OFR "
        "2011-1073); " + _USGS_PD),
    "modis_landuse_20class_30s_with_lakes": (
        "Noah-modified 20-category IGBP land use with inland lakes",
        "NASA MODIS (MCD12Q1-derived); " + _NASA),
    "soiltype_top_30s": (
        "16-category top-layer soil texture",
        "STATSGO inside CONUS (USDA NRCS, public domain) + " + _FAO),
    "soiltype_bot_30s": (
        "16-category bottom-layer soil texture",
        "STATSGO inside CONUS (USDA NRCS, public domain) + " + _FAO),
    "greenfrac_fpar_modis": (
        "monthly green-vegetation-fraction climatology",
        "NASA MODIS FPAR; " + _NASA),
    "lai_modis_10m": (
        "monthly leaf-area-index climatology (10 arc-min)",
        "NASA MODIS; " + _NASA),
    "albedo_modis": (
        "monthly surface albedo climatology",
        "NASA MODIS; " + _NASA),
    "maxsnowalb_modis": (
        "maximum snow albedo",
        "MODIS-derived (Barlage et al. 2005); " + _NASA),
    "soiltemp_1deg": (
        "1-degree annual-mean deep-soil temperature climatology",
        "ISLSCP-I (ECMWF 1987-88 analyses); Permitted Use \"Unstated\" at "
        "CEDA; not carried by this mirror"),
    "soiltemp_era5_1deg": (
        "1-degree annual-mean deep-soil temperature, built by fetch-geog "
        "from ERA5 (not carried by this mirror)",
        "ERA5 1990-2019 climatology (WeatherBench 2); Licence to Use "
        "Copernicus Products"),
    "soilgrids": (
        "SoilGrids250m soil categories (the default top and bottom soil "
        "texture), Noah-MP soil composition and four-layer texture (seven "
        "WPS datasets under one parent)",
        _SOILGRIDS),
    "modis_landuse_20class_30s": (
        "Noah-modified 20-category IGBP land use without a lake class "
        "(lakes are water); the `gpuwm mesh` door's native MPAS static",
        "NASA MODIS (MCD12Q1-derived); " + _NASA),
    "landuse_30s": (
        "USGS 24-category land use; the water mask of the `gpuwm mesh` "
        "door's native gravity-wave-drag statistics",
        "USGS Global Land Cover Characteristics (USGS EROS), distributed "
        "for WPS by NCAR; " + _USGS_PD),
    "lake_depth": (
        "30-arc-second lake depth for optional CLM lake physics",
        "Global Lake Database, GLDB (Kourzeneva et al. 2012, Tellus A 64, "
        "15640, doi:10.3402/tellusa.v64i0.15640): the tiles hold NCEP's GLDB "
        "grid's depths (every lake cell from 10S to the equator, 96-97 % of "
        "measured-depth cells at 40-50N and 60-70N); GLDB is CC BY "
        "(Choulga et al. 2019, Adv. Sci. Res. 16, 57), attribution "
        "required"),
    "orogwd3_10m": (
        "10-arc-minute GSL drag-suite terrain statistics in twenty "
        "datasets (large- and small-scale convexity, variance, asymmetry "
        "and effective length) for gwd_opt=3",
        "computed for NOAA GSL's drag suite from USGS GMTED2010 "
        "30-arc-second terrain; " + _USGS_PD + " source"),
    "bnu_soiltype_top": (
        "alternative 30-arc-second, 16-category top-layer soil texture",
        "listed by NCAR with no source or terms (likely Beijing Normal "
        "University's soil dataset, built partly on the FAO-UNESCO map); "
        "licence unclear, not carried by this mirror"),
    "bnu_soiltype_bot": (
        "alternative 30-arc-second, 16-category bottom-layer soil texture",
        "listed by NCAR with no source or terms (likely Beijing Normal "
        "University's soil dataset, built partly on the FAO-UNESCO map); "
        "licence unclear, not carried by this mirror"),
    "topo_30s": (
        "30-arc-second terrain elevation (native MPAS GTOPO30 option)",
        "USGS GTOPO30; " + _USGS_PD),
    "modis_landuse_20class_15s": (
        "15-arc-second Noah-modified IGBP land use (native MPAS "
        "MODIFIED_IGBP_MODIS_NOAH_15s option; WPS geog_data_res "
        "modis_15s)",
        "NASA MODIS (MCD12Q1, 500 m); " + _NASA),
    "lai_modis_30s": (
        "30-arc-second monthly MODIS leaf area index (WPS geog_data_res "
        "modis_lai)",
        "NASA MODIS, distributed for WPS by NCAR; " + _NASA),
    "greenfrac": (
        "monthly green-vegetation fraction (native MPAS NCEP option)",
        "NOAA NESDIS AVHRR green vegetation fraction (Gutman & Ignatov "
        "1998), the NCEP Noah field; " + _NOAA_PD),
    "albedo_ncep": (
        "monthly surface albedo (native MPAS NCEP option)",
        "NOAA NESDIS AVHRR snow-free albedo (Csiszar & Gutman 1999), the "
        "NCEP Noah field; " + _NOAA_PD),
    "maxsnowalb": (
        "maximum snow albedo (native MPAS NCEP option)",
        "the 1-degree maximum snow albedo field NOAA NCEP distributes "
        "with the Noah land model (Robinson & Kukla 1985, J. Clim. Appl. "
        "Meteor. 24, 402); no terms stated"),
    "erod": (
        "erodible surface fractions for sand, silt and clay dust classes",
        "GOCART dust source function (Ginoux et al. 2001); NCAR states no "
        "producer or terms; " + _DUST),
    "clayfrac_5m": (
        "5-arc-minute soil clay fraction for optional dust emissions",
        "FAO-UNESCO Digital Soil Map of the World particle sizes "
        "(LeGrand et al. 2019, GMD 12, 131); " + _DUST),
    "sandfrac_5m": (
        "5-arc-minute soil sand fraction for optional dust emissions",
        "FAO-UNESCO Digital Soil Map of the World particle sizes "
        "(LeGrand et al. 2019, GMD 12, 131); " + _DUST),
    "orogwd_10m": (
        "10-arc-minute subgrid orography statistics (VAR, CON, OA1-4, OL1-4) "
        "for orographic gravity-wave drag",
        "statistics of 30-arc-second USGS terrain (VAR tracks the "
        "standard deviation of GMTED2010 in each cell, r = 0.89); NCAR "
        "names no producer; " + _USGS_PD + " source"),
    "varsso_10m": (
        "10-arc-minute small-scale orography variance (VAR_SSO)",
        "variance of USGS GMTED2010 30-arc-second terrain in each cell "
        "(r = 0.998 against that variance); NCAR names no producer; "
        + _USGS_PD + " source"),
}

_WRF_PD = ("WRF public-domain notice: NCAR and UCAR make no proprietary claims "
           "and consider WRF to be in the public domain")
_WRF_TABLE = "Thompson microphysics lookup table generated by WRF v4.6.1's own table generator (module_mp_thompson)"
_FORK_TABLE = ("Thompson microphysics lookup table generated by the operational HRRR fork of WRF 3.9 "
               "(NOAA-EMC/HRRR v4.1.21, module_mp_thompson), compiled unmodified")

#: mirror path -> (contents, source and its terms), for TABLE_FILES.
_TABLE_PROVENANCE = {
    "CCN_ACTIVATE.BIN": (
        "CCN activation table of the aerosol-aware Thompson microphysics",
        "WRF's run directory, copied unmodified; " + _WRF_PD),
    "qr_acr_qsV2.dat": (_WRF_TABLE + " (rain-snow collection)", _WRF_PD),
    "qr_acr_qg_V4.dat": (_WRF_TABLE + " (rain-graupel collection)", _WRF_PD),
    "freezeH2O.dat": (_WRF_TABLE + " (drop freezing)", _WRF_PD),
    "thompson_aux_tables.dat": (_WRF_TABLE + " (auxiliary tables)", _WRF_PD),
    "thompson-wrf39-noaa-qr_acr_qs.dat": (_FORK_TABLE, _WRF_PD + " (in the fork's own README)"),
    "thompson-wrf39-noaa-qr_acr_qg.dat": (_FORK_TABLE, _WRF_PD + " (in the fork's own README)"),
    "thompson-wrf39-noaa-freezeH2O.dat": (_FORK_TABLE, _WRF_PD + " (in the fork's own README)"),
    "thompson-wrf39-noaa-thompson_aux_tables.dat": (_FORK_TABLE, _WRF_PD + " (in the fork's own README)"),
    "QNWFA_QNIFA_SIGMA_MONTHLY.dat": (
        "WRF's monthly water- and ice-friendly aerosol climatology for the "
        "aerosol-aware Thompson scheme (Thompson & Eidhammer 2014), "
        "decompressed from NCAR's QNWFA_QNIFA_SIGMA_MONTHLY.dat.bz2",
        "derived by NCAR from NASA GOCART 2001-2007 global simulations "
        "(Colarco et al. 2010, J. Geophys. Res. 115, D14207); " + _NASA
        + "; NCAR states no terms"),
    "cglc_modis_lcz/CGLC_MODIS_LCZ.tif": (
        "CGLC-MODIS-LCZ 100 m global land cover (2018), the default land "
        "cover of gpuwm's [static.highres]",
        "Demuzere M., He C., Martilli A. and Zonato A. (2023), "
        "doi:10.5281/zenodo.7670653, built from the Copernicus Global Land "
        "Service LC100 and the global Local Climate Zone map; CC BY 4.0, "
        "attribution required"),
}

#: The MPAS project's licence (MPAS-Model LICENSE, also on
#: mpas-dev.github.io/license.html).  The mesh download pages state no
#: separate terms for the mesh files; they are redistributed unmodified
#: with this notice and the project's credit.
_MPAS_NOTICE = """\
Copyright (c) 2013-2019,  Los Alamos National Security, LLC (LANS) (Ocean: LA-CC-13-047;
Land Ice: LA-CC-13-117) and the University Corporation for Atmospheric Research (UCAR).

All rights reserved.

LANS is the operator of the Los Alamos National Laboratory under Contract No.
DE-AC52-06NA25396 with the U.S. Department of Energy.  UCAR manages the National
Center for Atmospheric Research under Cooperative Agreement ATM-0753581 with the
National Science Foundation.  The U.S. Government has rights to use, reproduce,
and distribute this software.  NO WARRANTY, EXPRESS OR IMPLIED IS OFFERED BY
LANS, UCAR OR THE GOVERNMENT AND NONE OF THEM ASSUME ANY LIABILITY FOR THE USE
OF THIS SOFTWARE.  If software is modified to produce derivative works, such
modified software should be clearly marked, so as not to confuse it with the
version available from LANS and UCAR.

Additionally, redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1) Redistributions of source code must retain the above copyright notice, this
list of conditions and the following disclaimer.

2) Redistributions in binary form must reproduce the above copyright notice,
this list of conditions and the following disclaimer in the documentation and/or
other materials provided with the distribution.

3) None of the names of LANS, UCAR or the names of its contributors, if any, may
be used to endorse or promote products derived from this software without
specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""


class MeshPin(NamedTuple):
    """One MPAS mesh archive pinned in gpuwm-hex's global table."""

    name: str
    filename: str          # path in the repository, under MESH_DIR
    url: str               # the upstream (NCAR) URL the pin was taken from
    archive_bytes: int
    archive_sha256: str
    cells: int
    nominal_dx_m: float


def mesh_pins(table: Path | None) -> tuple[MeshPin, ...]:
    """The ``meshes`` rows of a gpuwm-hex ``global-runs.v1.json``."""

    if table is None:
        return ()
    rows = json.loads(Path(table).read_text(encoding="utf-8"))["meshes"]
    pins = []
    for name, row in sorted(rows.items(), key=lambda item: item[1]["cells"]):
        base = row["url"].rsplit("/", 1)[1]
        pins.append(MeshPin(name, f"{MESH_DIR}/{base}", row["url"],
                            int(row["archive_bytes"]), row["archive_sha256"],
                            int(row["cells"]), float(row["nominal_dx_m"])))
    return tuple(pins)


#: Pins whose licence keeps them off the mirror (FAO-UNESCO soil tiles,
#: ISLSCP-I soiltemp_1deg).  Snapshots before 2026-10-21 carried them;
#: ``prune`` deletes exactly these filenames and nothing else.
HELD_ARCHIVES = tuple(a for a in _ALL_ARCHIVES
                      if a.licence_hold and a.filename)


def _readme_text(archives=None, meshes=(), tables=None) -> str:
    archives = GEOG_ARCHIVES if archives is None else tuple(archives)
    meshes = tuple(meshes)
    tables = TABLE_FILES if tables is None else tuple(tables)
    rows = "\n".join(
        f"| `{a.filename}` | {a.archive_bytes:,} | `{a.archive_sha256}` |"
        for a in archives)
    rows += "".join(
        f"\n| `{m.filename}` | {m.archive_bytes:,} | `{m.archive_sha256}` |"
        for m in meshes)
    rows += "".join(
        f"\n| `{f.path}` | {f.archive_bytes:,} | `{f.archive_sha256}` |"
        for f in tables)
    table_section = ""
    if tables:
        table_rows = "\n".join(
            f"| `{f.path}` | {_TABLE_PROVENANCE[f.path][0]} | "
            f"{_TABLE_PROVENANCE[f.path][1]} |" for f in tables)
        table_section = f"""
## Physics tables and other pinned files

Other files gpuwm pins and reads from this mirror (`gpuwm fetch-tables`,
`gpuwm fetch-tables --wif`, `[static.highres]`), each with the same
SHA-256 pin gpuwm enforces from every source.

| file | contents | source and terms |
|---|---|---|
{table_rows}

The WRF tables are covered by the WRF Public Domain Notice: *WRF was
developed at the National Center for Atmospheric Research (NCAR) which is
operated by the University Corporation for Atmospheric Research (UCAR).
NCAR and UCAR make no proprietary claims, either statutory or otherwise,
to this version and release of WRF and consider WRF to be in the public
domain for use by any person or entity for any purpose without any fee or
charge. UCAR requests that any WRF user include this notice on any
partial or full copies of WRF. WRF is provided on an "AS IS" basis and any
warranties, either express or implied, including but not limited to
implied warranties of non-infringement, originality, merchantability and
fitness for a particular purpose, are disclaimed.*

`cglc_modis_lcz/CGLC_MODIS_LCZ.tif` is redistributed under CC BY 4.0
(<https://creativecommons.org/licenses/by/4.0/>) with this credit: *Land
cover: CGLC-MODIS-LCZ, Demuzere M., He C., Martilli A. and Zonato A.
(2023), doi:10.5281/zenodo.7670653; not modified.*  The aerosol
climatology derives from NASA GOCART simulations (Colarco et al. 2010);
credit NASA Goddard Space Flight Center and NCAR when using it.
"""
    prov = "\n".join(
        f"| `{a.dataset}` | {_PROVENANCE[a.dataset][0]} | "
        f"{_PROVENANCE[a.dataset][1]} |"
        for a in archives)
    absent = "\n".join(
        f"| `{a.dataset}` | {_PROVENANCE[a.dataset][1]} |"
        for a in NOT_MIRRORED)
    mesh_section = ""
    if meshes:
        mesh_rows = "\n".join(
            f"| `{m.filename}` | {m.cells:,} | {m.nominal_dx_m / 1000:g} km | "
            f"<{m.url}> |" for m in meshes)
        mesh_section = f"""
## MPAS-Atmosphere meshes

The quasi-uniform MPAS-Atmosphere mesh archives that `gpuwm-hex global`
reads, republished unmodified from the MPAS project's mesh downloads
(<https://mpas-dev.github.io/atmosphere/atmosphere_meshes.html>, NSF
NCAR MMM).  Each archive holds the SCVT mesh on the unit sphere
(`x1.N.grid.nc`), its connectivity file and partitionings, as the MPAS
project published it; the SHA-256 pins above are the ones gpuwm-hex
enforces for a download from this mirror and from NCAR alike.

| file | cells | nominal spacing | upstream |
|---|---|---|---|
{mesh_rows}

The MPAS project states no separate terms for its mesh files; MPAS is
distributed under the following licence, reproduced here with the
meshes.  Credit: *Meshes: MPAS-Atmosphere, NSF National Center for
Atmospheric Research, Mesoscale and Microscale Meteorology Laboratory
(Skamarock et al. 2012, Mon. Wea. Rev. 140, 3090); not modified.*
Neither LANS, UCAR nor NCAR endorses this mirror or the software that
reads it.

```
{_MPAS_NOTICE.rstrip()}
```
"""
    return f"""\
---
pretty_name: WPS_GEOG static geography mirror (ArWen)
license: other
license_name: mixed-public-domain-and-open-data
license_link: >-
  https://www2.mmm.ucar.edu/wrf/users/download/get_sources_wps_geog.html
tags:
  - weather
  - WRF
  - WPS
  - MPAS
  - static-geography
---

# WPS_GEOG static geography mirror (ArWen)

A **byte-for-byte mirror** of the NCAR WPS v4 geographical (static)
dataset tarballs that [ArWen](https://github.com/recastsystems/arwen)'s
static builders read, including the SoilGrids-derived `soilgrids`
archive{' and the MPAS-Atmosphere mesh archives `gpuwm-hex` reads' if meshes else ''}
-- republished here for CDN bandwidth and for when the upstream server
is unreachable.  The authoritative source is NCAR/UCAR's WPS
geographical data distribution:
<{NCAR_BASE_URL.rsplit('/', 2)[0]}/users/download/get_sources_wps_geog.html>
(tarballs under `{NCAR_BASE_URL}/`).  Nothing is modified: each file
here is the NCAR file whose SHA-256 gpuwm (gpuwm-hex, for the meshes)
pinned from a TLS download from UCAR (2026-07-29 for the first archives,
later dates for the others), and the pins below are enforced by `gpuwm
fetch-geog` for downloads from this mirror and from NCAR alike.

## Fetch

```bash
pip install gpuwm
gpuwm fetch-geog          # this mirror, verified against the pins
gpuwm fetch-geog --source ncar   # upstream instead
```

Or plain HTTPS: `.../resolve/main/<filename>` and untar the
tarballs into one directory (`soilgrids.tar.bz2` carries its seven
datasets under one parent; `gpuwm fetch-geog` lays them out).  `MANIFEST.sha256` is `sha256sum -c`
compatible.

## Not republished here

These pinned archives are not part of this mirror's pinned set, for the
reason given; `gpuwm fetch-geog` fetches them from NCAR when they are
named.  Snapshots before 2026-10-21 carried copies of the FAO-UNESCO
soil tiles and `soiltemp_1deg`; they were removed from this repository
on 2026-12-18.

| dataset | reason |
|---|---|
{absent}

## Pinned contents

| file | bytes | sha256 |
|---|---|---|
{rows}

## Provenance and attribution

These datasets are assembled and distributed publicly by NCAR/UCAR for
the WRF ecosystem (the NCAR download pages attach no licence or
citation text).  Underlying sources:

| dataset | contents | ultimate source |
|---|---|---|
{prov}

If you publish work built on these fields, credit NCAR/UCAR's WPS
geographical data distribution and the underlying providers (USGS for
GMTED2010, GTOPO30 and the land cover; NASA for the MODIS-derived
fields; NOAA for the AVHRR fields; ISRIC for SoilGrids250m; the GLDB
authors for lake depth).

`soilgrids.tar.bz2` is derived from ISRIC SoilGrids250m and is
redistributed here under CC BY 4.0
(<https://creativecommons.org/licenses/by/4.0/>), which requires this
credit: *Soil data: SoilGrids250m, ISRIC -- World Soil Information
(Hengl T. et al. 2017, "SoilGrids250m: Global gridded soil information
based on machine learning", PLOS ONE 12(2): e0169748,
doi:10.1371/journal.pone.0169748); WPS tiles generated by NCAR; not
modified.*

`lake_depth.tar.bz2` is the Global Lake Database (GLDB) lake depth, which
its authors publish under CC BY: *Lake depth: GLDB, Kourzeneva E.,
Asensio H., Martin E. and Faroux S. (2012), "Global gridded dataset of
lake coverage and lake depth for use in numerical weather prediction and
climate modelling", Tellus A 64, 15640, doi:10.3402/tellusa.v64i0.15640;
WPS tiles distributed by NCAR; not modified.*
{mesh_section}{table_section}
## Update policy

This mirror tracks the pins packaged in `gpuwm.geog_assets` (and, for the
meshes, gpuwm-hex's global table) -- it is re-snapshotted only together
with a release that updates those pins, never silently.
"""


def _verify(path: Path, filename: str, size_pin: int, sha_pin: str,
            failures: list) -> str | None:
    if not path.is_file():
        failures.append(f"{filename}: missing from {path.parent}")
        return None
    size = path.stat().st_size
    if size != size_pin:
        failures.append(f"{filename}: {size:,} B, pin says {size_pin:,} B")
        return None
    digest = sha256_file(path)
    if digest != sha_pin:
        failures.append(f"{filename}: sha256 {digest} does not match the "
                        f"pin {sha_pin}")
        return None
    return digest


def prepare(archives: Path, meshes=()) -> int:
    failures = []
    lines = []
    for archive in GEOG_ARCHIVES:
        digest = _verify(archives / archive.filename, archive.filename,
                         archive.archive_bytes, archive.archive_sha256,
                         failures)
        if digest:
            lines.append(f"{digest}  {archive.filename}")
            print(f"prepare: {archive.filename} verified against the pin")
    for mesh in meshes:
        digest = _verify(archives / mesh.filename, mesh.filename,
                         mesh.archive_bytes, mesh.archive_sha256, failures)
        if digest:
            lines.append(f"{digest}  {mesh.filename}")
            print(f"prepare: {mesh.filename} verified against the pin")
    for table in TABLE_FILES:
        digest = _verify(archives / table.path, table.path,
                         table.archive_bytes, table.archive_sha256, failures)
        if digest:
            lines.append(f"{digest}  {table.path}")
            print(f"prepare: {table.path} verified against the pin")
    if failures:
        print("prepare: REFUSED -- the mirror must match the packaged "
              "pins exactly:")
        for line in failures:
            print(f"  {line}")
        return 2
    (archives / MANIFEST_NAME).write_text("\n".join(lines) + "\n",
                                          encoding="utf-8", newline="\n")
    (archives / README_NAME).write_text(_readme_text(meshes=meshes),
                                        encoding="utf-8", newline="\n")
    print(f"prepare: wrote {archives / MANIFEST_NAME}")
    print(f"prepare: wrote {archives / README_NAME}")
    print("prepare: staging complete; publish with:\n"
          f"  python tools/publish_geog_mirror.py upload "
          f"--archives {archives}"
          + (" --mesh-table TABLE" if meshes else ""))
    return 0


def upload(archives: Path, repo: str, private: bool, meshes=()) -> int:
    names = ([a.filename for a in GEOG_ARCHIVES]
             + [m.filename for m in meshes] + [f.path for f in TABLE_FILES]
             + [MANIFEST_NAME, README_NAME])
    for name in names:
        if not (archives / name).is_file():
            print(f"upload: {name} missing from {archives}; run "
                  "`prepare` first")
            return 2
    manifest = (archives / MANIFEST_NAME).read_text(encoding="utf-8")
    unlisted = [n for n in names[:-2] if f"  {n}\n" not in manifest]
    if unlisted:
        print(f"upload: {MANIFEST_NAME} does not list {unlisted}; run "
              "`prepare` with the same arguments first")
        return 2
    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("upload: pip install 'gpuwm[publish]'  (and authenticate "
              "with `huggingface-cli login` or HF_TOKEN)")
        return 2
    api = HfApi()
    api.create_repo(repo_id=repo, repo_type="dataset", private=private,
                    exist_ok=True)
    api.upload_folder(
        repo_id=repo, repo_type="dataset", folder_path=str(archives),
        allow_patterns=names,
        commit_message="WPS_GEOG mirror snapshot: every mirrored archive "
                       "pinned in gpuwm.geog_assets"
                       + (" and the MPAS meshes pinned in gpuwm-hex"
                          if meshes else "")
                       + (", and the table files gpuwm's rows read from it"
                          if TABLE_FILES else "")
                       + ", NCAR bytes verified by prepare")
    print(f"upload: published to https://huggingface.co/datasets/{repo}")
    print("upload: smoke-check the resolve route with:\n"
          "  GPUWM_NETWORK_TESTS=1 python -m pytest "
          "tests/test_fetch_geog.py -m network -q")
    return 0


def _lfs_sha256(entry) -> str | None:
    lfs = getattr(entry, "lfs", None)
    if lfs is None:
        return None
    if isinstance(lfs, dict):
        return lfs.get("sha256")
    return getattr(lfs, "sha256", None)


def _live_sha256(api, repo: str, head: str, entry) -> str | None:
    """SHA-256 of a live mirror file: the LFS object id, or, for a small
    file the mirror keeps in git (CCN_ACTIVATE.BIN), its bytes hashed."""
    if getattr(entry, "lfs", None) is not None:
        return _lfs_sha256(entry)
    return sha256_file(Path(api.hf_hub_download(
        repo, entry.path, repo_type="dataset", revision=head)))


def prune(repo: str, apply: bool, meshes=()) -> int:
    """Delete the held-out archives from the live mirror, in one commit.

    Touches only filenames in :data:`HELD_ARCHIVES` whose live bytes
    match their pin, plus README.md and MANIFEST.sha256, which are
    rewritten to list exactly the pinned archives (and meshes) that stay.
    Any other file is left alone and reported.  Refuses (changes nothing)
    when a held file's live sha256 is not its pin, or a staying archive's
    live bytes do not match its pin.
    """
    try:
        from huggingface_hub import (CommitOperationAdd,
                                     CommitOperationDelete, HfApi)
    except ImportError:
        print("prune: pip install 'gpuwm[publish]'  (and authenticate "
              "with `huggingface-cli login` or HF_TOKEN)")
        return 2
    api = HfApi()
    head = api.dataset_info(repo).sha
    live = {e.path: e for e in api.list_repo_tree(
        repo, repo_type="dataset", recursive=True, revision=head)
        if hasattr(e, "size")}
    held_by_name = {a.filename: a for a in HELD_ARCHIVES}
    pinned_by_name = {a.filename: a for a in GEOG_ARCHIVES}
    mesh_by_name = {m.filename: m for m in meshes}
    table_by_name = {f.path: f for f in TABLE_FILES}
    service = {MANIFEST_NAME, README_NAME, ".gitattributes"}
    failures, doomed, kept, kept_meshes, other = [], [], [], [], []
    kept_tables = []
    for name, entry in sorted(live.items()):
        if name in held_by_name or name in pinned_by_name or (
                name in mesh_by_name or name in table_by_name):
            sha = _live_sha256(api, repo, head, entry)
        if name in held_by_name:
            pin = held_by_name[name]
            if sha != pin.archive_sha256 or entry.size != pin.archive_bytes:
                failures.append(f"{name}: live {entry.size:,} B sha256 "
                                f"{sha} is not the pin; not deleting it")
            else:
                doomed.append((name, entry.size, sha))
        elif name in pinned_by_name or name in mesh_by_name or name in table_by_name:
            pin = (pinned_by_name.get(name) or mesh_by_name.get(name)
                   or table_by_name[name])
            if sha != pin.archive_sha256 or entry.size != pin.archive_bytes:
                failures.append(f"{name}: live bytes differ from the pin")
            elif name in pinned_by_name:
                kept.append(pin)
            elif name in mesh_by_name:
                kept_meshes.append(pin)
            else:
                kept_tables.append(pin)
        elif name not in service:
            other.append(name)
    print(f"prune: {repo} at {head}")
    for name, size, sha in doomed:
        print(f"  delete  {name}  {size:,} B  sha256 {sha}")
    for pin in kept + kept_meshes:
        print(f"  keep    {pin.filename}  {pin.archive_bytes:,} B")
    for pin in kept_tables:
        print(f"  keep    {pin.path}  {pin.archive_bytes:,} B")
    for name in other:
        print(f"  ignore  {name}  (not in the pin table; left alone)")
    absent = [a.filename for a in GEOG_ARCHIVES if a.filename not in live]
    if absent:
        print(f"  (pins not on the mirror, unchanged: {', '.join(absent)})")
    if failures:
        print("prune: REFUSED, nothing changed:")
        for line in failures:
            print(f"  {line}")
        return 2
    kept_meshes = [m for m in meshes if m in kept_meshes]
    kept_tables = [f for f in TABLE_FILES if f in kept_tables]
    manifest = "".join(f"{a.archive_sha256}  {a.filename}\n"
                       for a in list(kept) + kept_meshes)
    manifest += "".join(f"{f.archive_sha256}  {f.path}\n" for f in kept_tables)
    readme = _readme_text(kept, kept_meshes, kept_tables)
    live_readme = Path(api.hf_hub_download(
        repo, README_NAME, repo_type="dataset", revision=head)).read_text(
            encoding="utf-8")
    if not doomed and live_readme == readme:
        print("prune: nothing to do (no held archive on the mirror; "
              "README current)")
        return 0
    if not apply:
        print(f"prune: dry run; {len(doomed)} file(s) would be deleted "
              f"and {README_NAME} + {MANIFEST_NAME} rewritten for "
              f"{len(kept) + len(kept_meshes) + len(kept_tables)} file(s).  "
              "Re-run with "
              "--apply.")
        return 0
    ops = [CommitOperationDelete(path_in_repo=name) for name, _, _ in doomed]
    ops += [CommitOperationAdd(path_in_repo=MANIFEST_NAME,
                               path_or_fileobj=manifest.encode("utf-8")),
            CommitOperationAdd(path_in_repo=README_NAME,
                               path_or_fileobj=readme.encode("utf-8"))]
    info = api.create_commit(
        repo, repo_type="dataset", operations=ops, parent_commit=head,
        commit_message="Remove the licence-held WPS_GEOG archives "
                       "(FAO-UNESCO soil tiles, ISLSCP-I soiltemp_1deg); "
                       "fetch-geog reads them from NCAR when named")
    after = {e.path for e in api.list_repo_tree(
        repo, repo_type="dataset", recursive=True, revision=info.oid)}
    still = [n for n, _, _ in doomed if n in after]
    lost = [a.filename for a in list(kept) + kept_meshes
            if a.filename not in after]
    lost += [f.path for f in kept_tables if f.path not in after]
    print(f"prune: committed {info.oid} ({info.commit_url})")
    if still or lost:
        print(f"prune: VERIFY FAILED: still present {still}, lost {lost}")
        return 2
    print(f"prune: verified: {len(doomed)} deleted, "
          f"{len(kept) + len(kept_meshes) + len(kept_tables)} kept")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "upload", "prune"):
        p = sub.add_parser(name)
        if name != "prune":
            p.add_argument("--archives", type=Path, required=True,
                           metavar="DIR",
                           help="directory holding the pinned tarballs "
                                f"(meshes under {MESH_DIR}/)")
        p.add_argument("--mesh-table", type=Path, metavar="JSON",
                       help="gpuwm-hex's hexcore/data/global-runs.v1.json: "
                            "also carry the MPAS mesh archives it pins")
        if name in ("upload", "prune"):
            p.add_argument("--repo", default=HF_MIRROR_REPO,
                           help=f"dataset repo id (default {HF_MIRROR_REPO})")
        if name == "upload":
            p.add_argument("--private", action="store_true",
                           help="create the repo private (flip public "
                                "after inspection)")
        if name == "prune":
            p.add_argument("--apply", action="store_true",
                           help="commit the deletion (default: dry run)")
    args = parser.parse_args(argv)
    meshes = mesh_pins(args.mesh_table)
    if args.command == "prepare":
        return prepare(args.archives, meshes)
    if args.command == "prune":
        return prune(args.repo, args.apply, meshes)
    return upload(args.archives, args.repo, args.private, meshes)


if __name__ == "__main__":
    sys.exit(main())
