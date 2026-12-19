"""Pre-push and pre-tag checks, kept outside the shared cut implementation."""
import hashlib
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

from tools.release import pypi_capacity
from tools.workflow_rehearsals import require_receipt

#: The geography mirror's own file listing (plain HTTPS, no account).
MIRROR_TREE_URL = "https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true"
#: One file of the mirror, as fetch-geog and fetch-tables read it.
MIRROR_FILE_URL = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"


class MirrorGap(RuntimeError):
    """A geography pin the release says the mirror serves is not on it with its pinned bytes."""


def capacity(cut, packet):
    """PyPI project storage read now for this packet; raises the refusal (pypi_capacity.CapacityError)."""
    return pypi_capacity.check_packet(packet, fetch=pypi_capacity.fetch_project,
        out=cut / "evidence/pypi-capacity.json")


def receipt_path(cut):
    return Path(os.environ.get("ARWEN_WORKFLOW_REHEARSAL", str(cut / "evidence/workflow-rehearsals.json")))


def workflow_receipt(cut, public_tree, commit):
    """The workflow-rehearsal receipt bound to commit; raises OSError when it is absent, ValueError when it binds
    to another commit or workflow census."""
    return require_receipt(receipt_path(cut), public_tree, commit)


def fetch_mirror_tree(repo):
    """Every file entry of the mirror's main branch, as the Hugging Face tree API lists it."""
    request = Request(MIRROR_TREE_URL.format(repo=repo), headers={"User-Agent": "gpuwm-release/1"})
    with urlopen(request, timeout=120) as response:
        return json.load(response)


def fetch_mirror_file(repo, path):
    """(bytes, SHA-256) of one mirror file, read from the route the fetch commands use."""
    request = Request(MIRROR_FILE_URL.format(repo=repo, path=path), headers={"User-Agent": "gpuwm-release/1"})
    digest, size = hashlib.sha256(), 0
    with urlopen(request, timeout=120) as response:
        for chunk in iter(lambda: response.read(1 << 20), b""):
            digest.update(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


def mirror_gaps(tree, read_file=None):
    """Compare the mirror's listing with every pinned file a gpuwm row reads from the mirror
    (gpuwm.geog_assets.mirror_pins: the geography archives that list 'hf' and the table, pinned-file and
    static-source rows with a mirror URL).

    Returns {"checked": n, "gaps": [...]}; a gap is a pinned file absent from the mirror, or present with another
    size or SHA-256.  The listing's LFS object id is the file's SHA-256; a small file the mirror keeps in git
    instead (CCN_ACTIVATE.BIN, 35 KB) is listed with its git blob id only, so read_file(path) -> (bytes, sha256)
    reads it (default: fetch_mirror_file on the mirror)."""
    from gpuwm import geog_assets
    files = {entry["path"]: entry for entry in tree if entry.get("type") == "file"}
    checked, gaps = 0, []
    for pin in geog_assets.mirror_pins():
        checked += 1
        entry = files.get(pin.path)
        if entry is None:
            gaps.append(f"{pin.path}: not on the mirror ({pin.table})")
            continue
        lfs = entry.get("lfs")
        if lfs:
            size, sha = lfs.get("size", entry.get("size")), lfs.get("oid")
        elif entry.get("size") != pin.archive_bytes:
            size, sha = entry.get("size"), None
        else:
            size, sha = (read_file or (lambda path: fetch_mirror_file(geog_assets.HF_MIRROR_REPO, path)))(pin.path)
        if size != pin.archive_bytes or sha != pin.archive_sha256:
            gaps.append(f"{pin.path}: the mirror holds {size} B sha256 {sha}, the pin is "
                        f"{pin.archive_bytes} B sha256 {pin.archive_sha256}")
    return {"checked": checked, "gaps": gaps}


def geog_mirror(cut, fetch=None, read_file=None):
    """Refuse the publish while the geography mirror lacks a pinned file this release reads from it.

    THE BREAKAGE THIS PREVENTS: on 2026-12-18 NCAR refused connections and every fresh `gpuwm fetch-geog` of
    gpuwm 3.0.17 stopped, because six archives of its default fetch had never been put on the mirror and no check
    compared the pin table with the mirror.  Publish the missing archives with tools/publish_geog_mirror.py (the
    upload is an outward act of its own), then publish the release."""
    from gpuwm import geog_assets
    report = mirror_gaps((fetch or fetch_mirror_tree)(geog_assets.HF_MIRROR_REPO), read_file)
    out = Path(cut) / "evidence/geog-mirror.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"repo": geog_assets.HF_MIRROR_REPO, **report}, indent=2) + "\n", encoding="utf-8")
    if report["gaps"]:
        raise MirrorGap("the geography mirror lacks pinned archives this release reads from it:\n  "
                        + "\n  ".join(report["gaps"]))
    return report


def check(cut, packet, public_tree, commit):
    workflow_receipt(cut, public_tree, commit)
    geog_mirror(cut)
    return capacity(cut, packet)
