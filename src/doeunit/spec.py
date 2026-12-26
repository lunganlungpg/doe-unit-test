"""Design tests without code: a TOML file next to the design table."""

from __future__ import annotations

import tomllib
from collections.abc import Callable
from pathlib import Path

from . import checks
from .design import Design, DesignError, read_table

KEYS = {"design", "fixed", "random", "factors", "sigma", "check"}


def load(path: str | Path) -> tuple[Design, list[tuple[str, Callable[[], object]]]]:
    """The design and a list of (name, function) for the checks of a .doe.toml file."""
    path = Path(path)
    with open(path, "rb") as f:
        spec = tomllib.load(f)
    if unknown := set(spec) - KEYS:
        raise ValueError(f"unknown keys in {path.name}: {', '.join(sorted(unknown))}")
    d = Design(
        read_table(path.parent / spec["design"]),
        spec["fixed"],
        spec.get("random", ()),
        spec.get("sigma"),
        spec.get("factors", ()),
    )
    c, tests = dict(spec.get("check", {})), []

    def add(name, f, *args, **kwargs):
        tests.append((name, lambda: f(d, *args, **kwargs)))

    if c.pop("full_rank", False):
        add("full_rank", checks.assert_full_rank)
    if c.pop("variances", False):
        add("variances", checks.assert_variances_estimable)
    for e in _list(d, c.pop("estimable", [])):
        add(f"estimable[{e}]", checks.assert_estimable, e)
    for treatment, block in c.pop("connected", {}).items():
        add(f"connected[{treatment}/{block}]", checks.assert_connected, treatment, block)
    if limit := c.pop("vif_below", None):
        add(f"vif_below[{limit:g}]", checks.assert_vif_below, limit)
    if omitted := c.pop("not_aliased", None):
        for o in omitted:
            add(f"not_aliased[{o}]", checks.assert_not_aliased, o)
    for e, df in c.pop("error_df", {}).items():
        add(f"error_df[{e}]", checks.assert_error_df, e, df)
    settings = {k: c.pop(k) for k in ("power", "alpha") if k in c}
    for e, size in c.pop("detects", {}).items():
        add(f"detects[{e}]", checks.assert_detects, e, size, **settings)
    if c:
        raise ValueError(f"unknown checks in {path.name}: {', '.join(sorted(c))}")
    if not tests:
        raise ValueError(f"{path.name} lists no checks")
    return d, tests


def _list(d: Design, value) -> list[str]:
    return d.effects() if value is True else list(value or [])


def run(path: str | Path) -> list[tuple[str, bool, str]]:
    """Run all checks of a file. Rows: name, passed, message."""
    out = []
    for name, f in load(path)[1]:
        try:
            r = f()
            text = ", ".join(f"{v:.3g}" for v in r.values()) if isinstance(r, dict) else ""
            out.append((name, True, text))
        except DesignError as e:
            out.append((name, False, str(e)))
    return out


def main(argv=None) -> int:
    """doe-check a.doe.toml b.doe.toml ... returns 1 if any check fails."""
    import argparse
    import sys

    p = argparse.ArgumentParser(prog="doe-check", description="Test experimental designs.")
    p.add_argument("files", nargs="+", help=".doe.toml files")
    failed = total = 0
    for file in p.parse_args(argv).files:
        print(file)
        try:
            rows = run(file)
        except (OSError, KeyError, ValueError) as e:
            print(f"  cannot read this specification: {e}", file=sys.stderr)
            return 2
        for name, ok, text in rows:
            total += 1
            failed += not ok
            print(f"  {'pass' if ok else 'FAIL'}  {name}" + (f"  ({text})" if ok and text else ""))
            if not ok:
                print("        " + text.replace("\n", "\n        "))
    print(f"{total - failed} passed, {failed} failed")
    return int(failed > 0)
