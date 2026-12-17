# ArWen (gpuwm)

ArWen runs WRF regional forecasts on GPUs and supplies atmospheric physics to
the MPAS mesh model in gpuwm-hex. The `gpuwm` command runs a regional WRF grid and
`gpuwm-hex` runs an MPAS mesh. CUDA is the default forecast backend for both. Rust tools read
weather inputs and write forecast files and maps.

Regional forecasts use fast numerics by default. The setting `GPUWM_WRF_EXACT=1` requests WRF's arithmetic and physics choices. In the A071 and A195 one-hour
3 km tests of gpuwm 3.0.3 (40 × 40 columns, 50 levels, 15 s steps, single
precision, one GPU and one process), every compared value matched stock scalar WRF 4.8.0. The recorded engine revisions were `1a4028d1f74` for A071 and `e8e6f5588d6` for A195. The
verification guide gives the inputs, scheme versions, output fields and
exclusions. [WRF comparison](https://github.com/recastsystems/arwen/blob/v3.0.17/docs/public/README-EVIDENCE.md#wrf-comparison)

## New in 3.0.14

- Fixes, on by default: a gfs_v17 start (`python -m gpuwm.gfs_v17_start`, and gpuwm-hex's gfs_v17 runs) no longer
  carries glacier soil into the land cells beside the ice, and holds every other land cell's soil moisture at its
  soil type's porosity where it would start more than a millionth above it.
- Fixes to opt-in derivatives: the gfs_v17 TEMPO adjoint follows `GPUWM_AD_STABILIZE=1` when
  `GPUWM_GFS_V17_ANALYTICAL_AD=1` is set; its binary64 twin runs on cards of compute capability 8.6 and 8.9, and
  its binary32 twin passes its dot tests on compute capability 12.x under CUDA 12's compiler. Forecasts are
  unchanged by these three.
- New: `gpuwm bench report RUN` prints a finished run's seconds per forecast hour and its own timings, and
  `gpuwm domain --grid NXxNY` writes a root of a stated size; the speed benchmark recipe gives every row its
  commands. [Benchmark recipe](https://github.com/recastsystems/arwen/blob/v3.0.17/docs/benchmarks.md)
  [Changes in 3.0.14](https://github.com/recastsystems/arwen/blob/v3.0.17/CHANGELOG.md)

## New in 3.0.13

- RRFS ensemble (REFS) members start forecasts through `gpuwm source-intermediate --source rrfs-ens --member N`,
  each composed with the same cycle's deterministic RRFS run, on CONUS, Alaska, Hawaii and Puerto Rico.
- Fast numerics (the default) runs five parts in their fast forms; forecast values move by round-off-sized
  amounts, and `GPUWM_FAST_DEFAULTS=0` restores the 3.0.12 default path: every history variable word-identical,
  the files differing in the `GPUWM_VERSION` attribute.
- Fixes: strict mode gives CPU WRF 4.6.1's words through 12 h on a 3 km 500 x 400 x 49 case; `gpuwm run --met-em`
  starts from met_em without SOILHGT, as real.exe does; a run with experimental switches on records them, and strict
  numerics refuses them at the door. [Changes in 3.0.13](https://github.com/recastsystems/arwen/blob/v3.0.17/CHANGELOG.md)

## New in 3.0.12

- Five experimental speed switches for regional runs, each off by default and
  refused under strict numerics: `GPUWM_RRTMG_FAST`, `GPUWM_THOMPSON_FAST_POW`
  and three dycore switches. Each changes forecast values. [Fast regional options](https://github.com/recastsystems/arwen/blob/v3.0.17/docs/regional-fast.md)
- By default the median step of a 3 km run with classic Thompson, YSU and
  Noah-MP took 29.45 to 29.54 ms instead of 31.94 to 32.89 ms on a 16 GB card of compute capability 12.0,
  with the same forecast from the same start.
- Fixes: a lake the driving model does not resolve no longer starts with
  another basin's air; `gpuwm go` stages the aerosol table the default 3 km
  suite reads; `[tiles]` and split runs of the 3 km HRRR-route case write the
  one-card run's history. [Changes in 3.0.12](https://github.com/recastsystems/arwen/blob/v3.0.17/CHANGELOG.md)

## New in 3.0.11

- A one-card memory refusal from `gpuwm check` or `gpuwm go --dry-run` now
  names the count of cards of the same kind that fits (`--devices N`,
  experimental). [Multi-GPU guide](https://github.com/recastsystems/arwen/blob/v3.0.17/docs/public/MULTIGPU.md)
- `gpuwm render` draws 3-D fields at a height, pressure or model level and
  observed NEXRAD radar on the model's map (experimental); NAM 218 analyses
  of 2012 to March 2017 can drive a regional run; `gpuwm les-batch` runs many
  small large-eddy members on one card (experimental).
- Fixes: the GFS v17 after-microphysics adjoint is the transpose of its
  tangent; RRFS static land use on meshes finer than its raster; wind barbs
  stay inside the map. [Changes in 3.0.11](https://github.com/recastsystems/arwen/blob/v3.0.17/CHANGELOG.md)

## New in 3.0.10

- The experimental option `GPUWM_FWD_SPEED=1` no longer refuses a global
  `gfs_v17` run for its shape; only strict numerics is refused. 3.0.9
  measured three shapes; other shapes are not measured by this release.
- The adjoint's derivative kernels run on a card architecture their checks
  never ran on, with one warning line, instead of refusing it.
  [Changes in 3.0.10](https://github.com/recastsystems/arwen/blob/v3.0.17/CHANGELOG.md)

## New in 3.0.9

- The experimental option `GPUWM_FWD_SPEED=1` now also speeds up regional WRF
  forecasts, as well as global `gfs_v17` forecasts. It
  changes forecast values. [GFS v17 guide](https://github.com/recastsystems/arwen/blob/v3.0.17/docs/gfs-v17.md)
- An experimental, faster tangent-linear of the GFS v17 physics step:
  `GPUWM_GFS_V17_ANALYTICAL_AD=1` (its adjoint pass is refused for now;
  `GPUWM_AD_STABILIZE=1` for long windows). [Adjoints and their checks](https://github.com/recastsystems/arwen/blob/v3.0.17/docs/adjoint.md#gfs-v17-column-and-forecast-checks)
- Fixes to the binary32 GFS v17 surface totals and to regional mesh cuts.
  [Changes in 3.0.9](https://github.com/recastsystems/arwen/blob/v3.0.17/CHANGELOG.md)

## Get ArWen

| Download | Requirements |
| --- | --- |
| [Windows desktop: GUI and TUI](https://github.com/recastsystems/arwen/releases/download/v2.9.0/ArWen-Desktop-1.0.10-Windows-x64.zip) | x86-64 Windows; compatible NVIDIA GPU and driver; internet for first setup |
| [Linux desktop: GUI and TUI](https://github.com/recastsystems/arwen/releases/download/v2.9.0/ArWen-Desktop-1.0.10-Linux-x64-pip.tar.gz) | x86-64 Linux, glibc 2.39 or newer, such as Ubuntu 24.04; Python 3.11 or newer; X11 or Wayland with working OpenGL |
| [Integration kit](https://github.com/recastsystems/arwen/releases/download/v3.0.17/ArWen-3.0.17-Integration-Kit.zip) | Developer guide, CLI/plan examples, catalogs, and client design notes |

The desktop archives contain the applications, native map library and map assets;
Windows includes a graphical setup launcher that downloads a private Python and
CUDA runtime on first use. The Python package `gpuwm` (below) carries the engine,
native processing tools and TUI in its Windows and Linux platform wheels. The
[release notes and checksums](https://github.com/recastsystems/arwen/releases/tag/v3.0.17)
list the exact artifacts and qualification records.

## Install

The platform wheels support Python 3.11 or newer on x86-64 Linux and Windows. In an activated virtual environment with a CUDA 13 NVIDIA driver, these commands install the forecast and rendering extras and check the runtime, native tools and physics tables.

```sh
python -m pip install 'gpuwm[all-cu13]==3.0.17'
gpuwm doctor
```

The corresponding extra for a CUDA 12 driver is `all-cu12`. The smaller `gpu-cu12` and
`gpu-cu13` extras install just the GPU runtime dependencies. The MPAS forecast commands also need gpuwm-hex 0.7.5 or newer in the same environment, with the extra that matches:
`gpuwm-hex[gpu-cu13]` beside `all-cu13` or `gpu-cu13`, and `gpuwm-hex[gpu-cu12]` beside `all-cu12` or `gpu-cu12` (its plain `gpu` extra is CUDA 12, and in a CUDA 13 environment it would replace the toolkit and add a second CuPy).

Pip installs three matching companions automatically. `gpuwm-data` supplies
physics tables. `gpuwm-kernels` and `gpuwm-kernels-startup` supply prebuilt
kernel assets. The platform wheels include the core native bridges for
decoding, preprocessing and rendering. On-demand bridges use the release asset
bundle. The setup guide covers pre-staging the assets, offline systems,
source builds and the desktop launchers. [Setup guide](https://github.com/recastsystems/arwen/blob/v3.0.17/docs/public/SETUP.md)

From a source checkout, `bash install.sh` on Linux or `powershell -File install.ps1` on Windows builds the native components. The explicit Bash invocation also works when an extracted archive lacks the executable bit and `./install.sh` reports `Permission denied`. For a missing dependency, `gpuwm doctor` gives a remedy as a command or a `#` comment explaining the manual step.

### Linux

On x86-64 Linux, the following commands create an environment for a CUDA 13
driver, stage the forecast inputs and check the installation. For a CUDA 12
driver the corresponding extra is `all-cu12`.

```bash
python3 -m venv .venv   # on Debian and Ubuntu, first: sudo apt install python3-venv
. .venv/bin/activate
python -m pip install 'gpuwm[all-cu13]==3.0.17'
gpuwm fetch-tables --wif   # optional before the first run
gpuwm fetch-geog
gpuwm doctor
```

`fetch-tables --wif` stages the physics lookup tables and WRF's monthly
water- and ice-friendly aerosol climatology (`QNWFA_QNIFA_SIGMA_MONTHLY.dat`,
225 MB), which the default suite finer than 4 km (aerosol-aware Thompson,
`mp_physics = 28`) reads. A run stages whatever of them is missing itself,
before its forecast starts, and stops by name if it cannot; offline,
`gpuwm fetch-tables --wif --from DIR` takes them from a folder.

`fetch-geog` sets up the global geography every forecast builds its terrain,
land use and soil from, once per computer. It downloads about 2.7 GB and
takes about 32 GB of disk once unpacked, including the land-use datasets
`gpuwm mesh` builds MPAS statics from. `--list` shows each dataset and its
size without downloading. `--datasets wrf` stages only what regional forecasts
read (about 2.6 GB, about 28 GB unpacked); `gpuwm doctor` then reports the
mesh geography as missing. Without the geography a forecast is refused at its
start. The Windows steps below stage the same geography.

### Windows

In PowerShell on x86-64 Windows, the following commands create an environment
for a CUDA 12 driver, stage the forecast inputs and check the installation.
For a CUDA 13 driver the corresponding extra is `all-cu13`.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install 'gpuwm[all-cu12]==3.0.17'
gpuwm fetch-tables --wif   # optional before the first run
gpuwm fetch-geog
gpuwm doctor
```

The Windows desktop archive includes the graphical and terminal applications.
Its setup launcher downloads a private Python and CUDA runtime on first use.
It requires an x86-64 system with a compatible NVIDIA GPU, driver and an
internet connection for setup. [Windows desktop download](https://github.com/recastsystems/arwen/releases/download/v2.9.0/ArWen-Desktop-1.0.10-Windows-x64.zip)

### Without an NVIDIA GPU

On a CPU, `python -m pip install gpuwm==3.0.17` installs the base package.
It can fetch data, prepare inputs with `gpuwm prep --preprocess-backend cpu`,
run `gpuwm doctor`, render existing output and extract soundings. Forecast
stepping requires a GPU, including through `gpuwm.core.dycore.step`. NumPy states support preparation and export.
For a CUDA installation, `gpuwm check` sizes the forecast and `gpuwm doctor` identifies the runtime and matching extra.
[CPU preparation walkthrough](https://github.com/recastsystems/arwen/blob/v3.0.17/docs/public/WITHOUT-A-GPU.md)

On supported AMD hardware, the experimental backend is opt-in with
`--backend amd` or `GPUWM_BACKEND=amd`. The backend guide lists the ROCm
installation steps, single-card measurements and numerical limits.
[AMD backend](https://github.com/recastsystems/arwen/blob/v3.0.17/docs/amd-backend.md)

## Five-minute quickstart

This command creates a three-hour regional forecast plan for
southeast Missouri from the 21 May 2024 00 UTC GFS cycle. The example sets a 32 GiB memory budget with `--card 32gb`.

```sh
gpuwm domain --point 37.5,-90 --point-extent-km 720 --root-dx 12 --card 32gb --source gfs --cycle 2024-05-21T00 --hours 3 --out forecast.toml
```

`forecast.toml` records the grid and physics. `forecast.namelist.wps` records
the projection. The first run needs terrain, soils and land use.
The default set downloads about 2.7 GB and takes about 32 GB of disk once unpacked.

```sh
gpuwm fetch-geog --config forecast.toml
gpuwm go forecast.toml --dry-run
```

The preview shows the source cycle, forecast window, stages and output
location. The same command without `--dry-run` starts the forecast.
The run folder printed by the command contains the forecast history and maps.

## MPAS forecast timings

With the `gfs_v17` suite at 60 km, the 24-hour binary64 forecast from 21 May 2024 00 UTC recorded its final output modification after 673.1 seconds with cold caches and 347.6 seconds with warm caches. Both used one reserved 96 GB GPU of compute capability 12.0 (the exact model is recorded in both receipts), 163,842 cells, 55 levels and a 360-second step. Elapsed time starts at launch and includes initialization and hourly output up to that file modification. The receipts identify engine `fbf7a4d20d` and hex `0037af998`. The hex benchmark page gives the measured differences, timings by mesh, source revisions and rerun commands. [Benchmark tables](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.0/tree/docs/benchmarks.md) · [Cold receipt](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.0/tree/benchmarks/receipts/global-60-cold.json) · [Warm receipt](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.0/tree/benchmarks/receipts/global-60-warm.json)

## Guides

- Forcing, nests and physics. [Configuration](https://github.com/recastsystems/arwen/blob/v3.0.17/docs/public/CONFIGURATION.md) · [Sources](https://github.com/recastsystems/arwen/blob/v3.0.17/docs/public/SOURCES.md) · [Physics](https://github.com/recastsystems/arwen/blob/v3.0.17/docs/public/PHYSICS.md) · [Smoke and air quality](https://github.com/recastsystems/arwen/blob/v3.0.17/docs/public/SMOKE-AND-AIR-QUALITY.md)
- WRF inputs, forecast restarts and multi-GPU runs. [Pipeline stages](https://github.com/recastsystems/arwen/blob/v3.0.17/docs/public/PIPELINE-STAGES.md) · [WRF inputs](https://github.com/recastsystems/arwen/blob/v3.0.17/docs/public/WRF-INPUTS.md) · [Multi-GPU guide](https://github.com/recastsystems/arwen/blob/v3.0.17/docs/public/MULTIGPU.md)
- Sensitivity to the starting state. [Adjoints and their checks](https://github.com/recastsystems/arwen/blob/v3.0.17/docs/adjoint.md) · [PyTorch interface](https://github.com/recastsystems/arwen/blob/v3.0.17/docs/ad-torch.md)
- Speed benchmarks: case, commands and statistic of each row. [Benchmark recipe](https://github.com/recastsystems/arwen/blob/v3.0.17/docs/benchmarks.md)
- Commands, output fields and products. [CLI manual](https://github.com/recastsystems/arwen/blob/v3.0.17/docs/public/CLI-USER-MANUAL.md) · [Output variables](https://github.com/recastsystems/arwen/blob/v3.0.17/docs/public/OUTPUT-VARIABLES.md) · [GRIB2 export](https://github.com/recastsystems/arwen/blob/v3.0.17/docs/grib2-export.md)

Sub-kilometer storm diagnostics are not resolved tornado dynamics;
the [scale note](https://github.com/recastsystems/arwen/blob/v3.0.17/docs/public/RESOLVED-SCALE.md) explains their interpretation.

The provenance index identifies the upstream sources and verification records for individual physics ports. [Source provenance](https://github.com/recastsystems/arwen/blob/v3.0.17/PROVENANCE.md)

## Report a problem

A problem report includes the gpuwm version, platform, command and error text.
`gpuwm report RUN --output diagnostics.zip` collects diagnostics for a run.
The reporting guide lists the contents to review for private information before
sharing the archive. [Reporting guide](https://github.com/recastsystems/arwen/blob/v3.0.17/docs/public/REPORTING-A-PROBLEM.md) · [GitHub issues](https://github.com/recastsystems/arwen/issues)

ArWen is research software. Use official meteorological services for safety
warnings. The engine uses the Apache 2.0 license. Third-party components
retain their terms. [License](https://github.com/recastsystems/arwen/blob/v3.0.17/LICENSE) · [Notices](https://github.com/recastsystems/arwen/blob/v3.0.17/NOTICE)
