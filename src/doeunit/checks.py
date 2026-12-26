"""Assertions about designs. Each returns its numbers or raises DesignError."""

from __future__ import annotations

import itertools

import numpy as np

from .design import Design, DesignError, _labels
from .quantities import (
    Precision,
    alias_matrix,
    components,
    detectable,
    inflation,
    is_estimable,
    rank,
    relations,
)


def _effects(d: Design, effects) -> list[str]:
    if effects is None:
        return d.effects()
    return [effects] if isinstance(effects, str) else list(effects)


def _raise(problems: list[str]) -> None:
    if problems:
        raise DesignError("\n".join(problems))


def _empty_cells(d: Design) -> list[str]:
    out = []
    for term in d.fixed:
        if len(term) < 2 or any(f not in d.factors for f in term):
            continue
        present = set(zip(*(_labels(d.table[f]) for f in term)))
        for cell in itertools.product(*(d.levels[f] for f in term)):
            if cell not in present:
                out.append("no unit has " + " and ".join(f"{f}={k}" for f, k in zip(term, cell)))
    return out


def assert_estimable(d: Design, effects=None) -> int:
    """Every comparison of the effects can be estimated. Returns how many were checked."""
    bad, count = [], 0
    for e in _effects(d, effects):
        rows = d.rows(e)
        lost = [name for name, l in rows if not is_estimable(d.X, l)]
        count += len(rows)
        if lost:
            shown = ", ".join(lost[:4]) + (" ..." if len(lost) > 4 else "")
            bad.append(f"not estimable ({len(lost)} of {len(rows)}): {shown}")
    if bad:
        reasons = _empty_cells(d) or relations(d.X, d.names)
        bad += [f"  because {r}" for r in reasons[:6]]
    _raise(bad)
    return count


def assert_full_rank(d: Design) -> int:
    """The columns of X are linearly independent. The message names the dependencies."""
    r = rank(d.X)
    if r < d.X.shape[1]:
        _raise(
            [f"X has {d.X.shape[1]} columns but rank {r}:"]
            + [f"  {t}" for t in relations(d.X, d.names)[:8]]
        )
    return r


def assert_vif_below(d: Design, limit: float = 5.0) -> dict[str, float]:
    """No term loses more than this factor in variance to the other terms."""
    v = inflation(d)
    _raise([f"variance inflation of {k} is {x:.3g} > {limit:g}" for k, x in v.items() if x > limit])
    return v


def assert_not_aliased(d: Design, omitted, limit: float = 0.0) -> float:
    """Effects left out of the model bias the fitted ones by at most `limit` per unit."""
    bad, worst = [], 0.0
    for o in [omitted] if isinstance(omitted, str) else omitted:
        A, fitted, extra = alias_matrix(d, o)
        worst = max(worst, float(np.abs(A[1:]).max(initial=0.0)))
        for i, j in zip(*np.where(np.abs(A) > limit + 1e-9)):
            if i > 0:  # the mean may be biased
                bad.append(
                    f"{fitted[i]} is biased by {A[i, j]:+.3g} x {extra[j]}, which is not fitted"
                )
    _raise(bad)
    return worst


def assert_connected(d: Design, treatment: str, block: str) -> int:
    """All levels of `treatment` can be compared within the levels of `block`."""
    g = components(d.table[treatment], d.table[block])
    if len(g) > 1:
        text = " | ".join(", ".join(x[:6]) + (" ..." if len(x) > 6 else "") for x in g)
        _raise([f"{treatment} falls into {len(g)} groups that share no {block}: {text}"])
    return len(d.levels.get(treatment, g[0]))


def assert_error_df(d: Design, effects=None, at_least: float = 1.0) -> dict[str, float]:
    """Enough denominator degrees of freedom for each effect (its weakest comparison)."""
    p, out, bad = Precision(d), {}, []
    for e in _effects(d, effects):
        rows = [(n, l) for n, l in d.rows(e) if is_estimable(d.X, l)]
        if not rows:
            bad.append(f"{e} has no estimable comparison")
            out[e] = 0.0
            continue
        name, df = min(((n, p.df(l)) for n, l in rows), key=lambda t: t[1])
        out[e] = df
        if df < at_least - 1e-6:
            naive = d.n - rank(d.X)
            why = (
                "its error variance cannot be estimated"
                if df == 0
                else f"a model without random terms would claim {naive}"
            )
            bad.append(f"{name} has {df:.3g} error degrees of freedom < {at_least:g}; {why}")
    _raise(bad)
    return out


def assert_variances_estimable(d: Design) -> None:
    """The design can separate all variance components."""
    if not Precision(d).identifiable():
        _raise([f"the variances of {', '.join([*d.Z, 'residual'])} cannot be separated"])


def assert_detects(
    d: Design, effects, difference: float, power: float = 0.8, alpha: float = 0.05
) -> dict[str, float]:
    """A true difference of this size is found with the given power, for every comparison."""
    p, out, bad = Precision(d), {}, []
    for e in _effects(d, effects):
        worst, name = 0.0, e
        for n, l in d.rows(e):
            ok = is_estimable(d.X, l)
            m = detectable(p.variance(l) ** 0.5, p.df(l), alpha, power) if ok else np.inf
            if m > worst:
                worst, name = m, n
        out[e] = worst
        if worst > difference * (1 + 1e-9):
            bad.append(
                f"{name}: the smallest difference found with {power:.0%} power is "
                f"{worst:.3g} > {difference:g}"
            )
    _raise(bad)
    return out
