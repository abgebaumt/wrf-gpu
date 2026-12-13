"""Compiler-bound pack codec shared with hex (gpuwm.kernel-pack/v1)."""
from __future__ import annotations

import hashlib
import json
import lzma
import os
from pathlib import Path
import tempfile

SCHEMA = "gpuwm.kernel-pack/v1"
MAX_ENTRIES = 16000


def digest(arguments) -> str:
    return hashlib.sha256(json.dumps(arguments, sort_keys=True).encode("utf-8")).hexdigest()


#: Each .xz pack's decoded JSON, kept once per pack file under CuPy's kernel cache, so every engine process that
#: reads the pack (the kernel pre-warm, the preparation, the forecast runner) reads plain JSON instead of
#: decompressing it again. THE BREAKAGE (an ArWen 3 km 2 h Morrison run on an RTX 4090, 9 Dec 2026): gpuwm 3.0.13
#: decompressed its four packs, 150 MB of xz, in each of those processes: 4.2 s of the 5.7 s kernel_aot.Pack() took
#: on one core, three times a run, before the forecast's first step. A copy is named by the pack's path, size, mtime
#: and inode, written whole under a temporary name and renamed, and read() still checks every entry's recorded
#: digest; a copy that does not read as its pack is dropped and the pack decoded again.
DECODED_SUBDIR = "gpuwm-kernel-packs-decoded"


def _decoded_directory() -> Path:
    override = os.environ.get("CUPY_CACHE_DIR", "").strip()
    return (Path(override) if override else Path.home() / ".cupy" / "kernel_cache") / DECODED_SUBDIR


def _decoded_path(path: Path, st) -> Path:
    name = hashlib.sha256(str(Path(path).resolve()).encode("utf-8")).hexdigest()[:16]
    stamp = hashlib.sha256(f"{st.st_size}:{st.st_mtime_ns}:{st.st_ino}".encode("utf-8")).hexdigest()[:16]
    return _decoded_directory() / f"{name}-{stamp}.json"


def _decoded_write(path: Path, st, data: bytes) -> None:
    """Keep `data`, the pack's decoded bytes, when the pack is still the file `st` describes. Never raises."""
    try:
        now = Path(path).stat()
        if (now.st_size, now.st_mtime_ns, now.st_ino) != (st.st_size, st.st_mtime_ns, st.st_ino):
            return
        target = _decoded_path(path, st)
        target.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(prefix=".decoded.", dir=target.parent)
        try:
            with os.fdopen(handle, "wb") as stream:
                stream.write(data)
            os.chmod(temporary, 0o644)
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        for older in target.parent.glob(target.name.split("-")[0] + "-*.json"):
            if older != target:
                older.unlink(missing_ok=True)
    except OSError:
        pass


def _drop_decoded(path: Path) -> bool:
    """Remove the decoded copy of the pack at `path`; True when there was one."""
    try:
        _decoded_path(path, Path(path).stat()).unlink()
        return True
    except OSError:
        return False


def _load(path: Path):
    path = Path(path)
    if not str(path).endswith(".xz"):
        return json.loads(path.read_bytes().decode("utf-8"))
    st = path.stat()
    try:
        return json.loads(_decoded_path(path, st).read_bytes().decode("utf-8"))
    except (OSError, ValueError):
        pass  # no decoded copy yet, or one that does not read: decode the pack
    data = lzma.decompress(path.read_bytes())
    _decoded_write(path, st, data)
    return json.loads(data.decode("utf-8"))


def compiler_of(path) -> dict | None:
    """The identity a pack was built under, or None when the file is unreadable."""
    try:
        document = _load(Path(path))
    except (OSError, ValueError, lzma.LZMAError):
        return None
    compiler = document.get("compiler") if isinstance(document, dict) else None
    return compiler if isinstance(compiler, dict) else None


def read(path, compiler) -> list[dict]:
    try:
        return _read(path, _load(Path(path)), compiler)
    except ValueError:
        # A decoded copy that does not hold its pack's entries: drop it and read the pack itself.
        if not _drop_decoded(Path(path)):
            raise
        return _read(path, _load(Path(path)), compiler)


def _read(path, document, compiler) -> list[dict]:
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise ValueError(f"{path}: not a {SCHEMA} document")
    if document.get("compiler") != compiler:
        raise ValueError(f"{path}: built for compiler {document.get('compiler')!r}, "
                         f"this process has {compiler!r}")
    records = document.get("entries")
    if not isinstance(records, list) or len(records) > MAX_ENTRIES:
        raise ValueError(f"{path}: entries missing or over {MAX_ENTRIES}")
    rows = []
    for record in records:
        arguments = record.get("arguments") if isinstance(record, dict) else None
        if not isinstance(arguments, dict) or record.get("sha256") != digest(arguments):
            raise ValueError(f"{path}: an entry does not match its recorded digest")
        rows.append(arguments)
    return rows


def write(path, compiler, entries) -> None:
    path = Path(path)
    entries = list(entries)
    if len(entries) > MAX_ENTRIES:
        raise ValueError(f"{len(entries)} entries exceed the {MAX_ENTRIES} cap")
    document = {"schema": SCHEMA, "compiler": compiler,
                "entries": [{"sha256": digest(row), "arguments": row} for row in entries]}
    data = (json.dumps(document, sort_keys=True) + "\n").encode("utf-8")
    if str(path).endswith(".xz"):
        data = lzma.compress(data, preset=9 | lzma.PRESET_EXTREME)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=".kernel-pack.", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
        # mkstemp creates 0600; a pack is package data every user must read.
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
