"""Ensemble run totals carry the start they count from (`totals_since`), so their maps name the period.

The breakages this prevents (12 Dec 2026): (1) a pooled storm-scale ensemble's run-total rain maps read "Ensemble
probability-matched mean forecast precipitation (in)" at every hour, with no period; gpuwm now writes the aggregate's
`totals_since` (the pooled collector from the product's start, the run's collector and its resume from the run's start)
and the renderer (rw-wrfbatch ensemble_products) titles the totals from it. (2) When only the spool's constructor knew
`totals_since`, the isolated product worker, which builds its spool with ``NativeDiagnosticSpool.__new__`` and sets each
attribute itself, raised "'NativeDiagnosticSpool' object has no attribute 'totals_since'" in ``_finish`` and every
member forecast's in-forecast product step failed.
"""
import ast
import datetime as dt
import inspect
from pathlib import Path

from gpuwm.ensemble import batch_product_output
from gpuwm.ensemble.batch_product_output import NativeDiagnosticSpool

ROOT = Path(__file__).resolve().parents[1] / "gpuwm" / "ensemble"


def _self_reads(tree, cls, method):
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == cls)
    fn = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == method)
    return {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
            and n.value.id == "self" and isinstance(n.ctx, ast.Load)}


def test_every_attribute_finish_reads_plainly_is_set_by_the_isolated_worker():
    out = ast.parse((ROOT / "batch_product_output.py").read_text(encoding="utf-8"))
    reads = _self_reads(out, "NativeDiagnosticSpool", "_finish")
    sets = {n.attr for n in ast.walk(ast.parse((ROOT / "product_worker.py").read_text(encoding="utf-8")))
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "spool"
            and isinstance(n.ctx, ast.Store)}
    methods = {n.name for n in ast.walk(out) if isinstance(n, ast.FunctionDef)}
    assert "totals_since" in sets
    missing = sorted(a for a in reads - sets - methods if not a.startswith("__"))
    assert missing == [], f"_finish reads self.{missing} which the isolated worker's spool never sets"


def test_the_parent_names_the_start_in_the_workers_request_and_the_worker_takes_it():
    out = (ROOT / "batch_product_output.py").read_text(encoding="utf-8")
    worker = (ROOT / "product_worker.py").read_text(encoding="utf-8")
    assert 'request["totals_since"] = self.totals_since' in out
    assert "spool.totals_since = totals_since" in worker
    assert 'getattr(self, "totals_since", None)' in out


def test_the_spool_and_every_collector_carry_the_start():
    assert "totals_since" in inspect.signature(NativeDiagnosticSpool.__init__).parameters
    assert "totals_since=self.start_time" in inspect.getsource(batch_product_output.HeadlineDiagnosticCollector)
    assert 'totals_since=getattr(collector, "start_time", None)' in (ROOT / "collector_resume.py").read_text(
        encoding="utf-8")
    assert "totals_since=origin" in (ROOT / "pool.py").read_text(encoding="utf-8")


def test_the_stamp_is_spelled_as_an_aggregates_valid_time():
    from gpuwm.ensemble.batch_product_output import totals_stamp
    assert totals_stamp(dt.datetime(2026, 12, 12, 0)) == "2026-12-12_00:00:00"
    assert totals_stamp("2026-12-12T06:00:00") == "2026-12-12_06:00:00"
    assert totals_stamp("2026-12-12_06:00:00") == "2026-12-12_06:00:00"
