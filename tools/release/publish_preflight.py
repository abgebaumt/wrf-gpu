"""Pre-push and pre-tag checks, kept outside the shared cut implementation."""
import os
from pathlib import Path

from tools.release import pypi_capacity
from tools.workflow_rehearsals import require_receipt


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


def check(cut, packet, public_tree, commit):
    workflow_receipt(cut, public_tree, commit)
    return capacity(cut, packet)
