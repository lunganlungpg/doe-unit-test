"""A planned experiment: its table, its model and the matrices that follow from them."""

from __future__ import annotations

import csv
import itertools
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np


class DesignError(AssertionError):
    """A design does not have a property that was promised."""


def read_table(path: str | Path) -> dict[str, np.ndarray]:
    """Read a CSV file. Columns of numbers become covariates, all others factors.

    A plan has no gaps, so an empty cell is an error. So is "NA" in a column of numbers: it would
    turn a covariate into a factor with one level for each number.
    """
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} has no rows")
    if None in rows[0] or any(None in r for r in rows):
        raise ValueError(f"{path} has a line with more cells than the header")
    table = {}
    for name in rows[0]:
        column = [(r[name] or "").strip() for r in rows]
        gap = [i for i, x in enumerate(column, 2) if not x]
        if gap:
            raise ValueError(f"{path}, line {gap[0]}: '{name.strip()}' is empty")
        number = [_number(x) for x in column]
        missing = [i for i, x in enumerate(column, 2) if x.lower() in ("na", "nan", "-", ".")]
        if missing and any(x is not None for x in number):
            raise ValueError(
                f"{path}, line {missing[0]}: '{name.strip()}' is a column of numbers, "
                f"but this cell says '{column[missing[0] - 2]}'"
            )
        table[name.strip()] = np.array(column if None in number else number)
    return table


def _number(text: str) -> float | None:
    try:
        x = float(text)
    except ValueError:
        return None
    return x if np.isfinite(x) else None


def expand(formula: str) -> list[tuple[str, ...]]:
    """'A*B + x' becomes [('A',), ('B',), ('x',), ('A', 'B')], ordered by size."""
    terms: list[tuple[str, ...]] = []
    for part in filter(None, (p.strip() for p in formula.split("+"))):
        if part == "1":
            continue
        factors = [f.strip() for f in part.split("*")]
        for k in range(1, len(factors) + 1):
            for combo in itertools.combinations(factors, k):
                term = tuple(x.strip() for c in combo for x in c.split(":"))
                if term not in terms:
                    terms.append(term)
    return sorted(terms, key=len)


def _labels(column: np.ndarray) -> np.ndarray:
    if column.dtype.kind == "f" and np.all(column == np.round(column)):
        return column.astype(int).astype(str)
    return column.astype(str)


class Design:
    """The matrices of a linear mixed model y = X b + Z1 u1 + ... + e.

    table: columns of equal length, one row for each unit that will be measured.
    fixed: formula such as "variety * nitrogen + depth". A column of numbers is a covariate
    unless it is listed in `factors`. Powers are written depth^2.
    random: terms such as ["block", "block:nitrogen"]. The residual is added by itself.
    sigma: standard deviations that you expect, by random term, and "residual".
    """

    def __init__(
        self,
        table: Mapping[str, Sequence],
        fixed: str,
        random: Sequence[str] = (),
        sigma: Mapping[str, float] | None = None,
        factors: Sequence[str] = (),
    ):
        self.table = {k: np.asarray(v) for k, v in table.items()}
        lengths = {len(v) for v in self.table.values()}
        if len(lengths) != 1:
            raise ValueError("all columns must have the same length")
        self.n = lengths.pop()
        self.factors = {
            k for k, v in self.table.items() if v.dtype.kind not in "fiu" or k in factors
        }
        self.fixed, self.random = expand(fixed), [str(r).replace(" ", "") for r in random]
        for name in {re.sub(r"\^\d+$", "", f) for t in self.fixed for f in t} | {
            f for r in self.random for f in r.split(":")
        }:
            if name not in self.table:
                raise ValueError(f"the table has no column '{name}'")
        self.levels = {k: list(dict.fromkeys(_labels(self.table[k]))) for k in self.factors}
        self.X, self.names, self.assign = self._matrix(self.table, self.n)
        self.Z = {r: self._indicator(r) for r in self.random}
        self._set_sigma(sigma)

    @classmethod
    def from_matrices(cls, X, Z: Mapping[str, np.ndarray] | None = None, names=None, sigma=None):
        """Use your own model matrix and incidence matrices of the random effects."""
        d = cls.__new__(cls)
        d.X = np.atleast_2d(np.asarray(X, float))
        d.n = len(d.X)
        d.names = list(names) if names is not None else [f"x{i}" for i in range(d.X.shape[1])]
        d.assign, d.fixed = np.arange(d.X.shape[1]), [(n,) for n in d.names]
        d.Z = {k: np.asarray(v, float) for k, v in (Z or {}).items()}
        d.random, d.table, d.factors, d.levels = list(d.Z), {}, set(), {}
        if any(len(z) != d.n for z in d.Z.values()):
            raise ValueError("X and Z need the same number of rows")
        d._set_sigma(sigma)
        return d

    def _set_sigma(self, sigma):
        sigma = {k.replace(" ", ""): float(v) for k, v in (sigma or {}).items()}
        unknown = set(sigma) - set(self.Z) - {"residual"}
        if unknown:
            raise ValueError(f"sigma names no random term: {', '.join(sorted(unknown))}")
        self.sigma = {**dict.fromkeys(self.Z, 1.0), "residual": 1.0, **sigma}

    # --- coding -------------------------------------------------------------------------

    def _code(self, factor: str, column: np.ndarray) -> tuple[np.ndarray, list[str]]:
        """Deviation coding, so that a balanced factorial has orthogonal terms."""
        levels = self.levels[factor]
        A = (_labels(np.asarray(column))[:, None] == np.array(levels)[None, :]).astype(float)
        if len(levels) == 2:
            return (A[:, :1] - A[:, 1:]), [factor]
        return A[:, :-1] - A[:, -1:], [f"{factor}[{k}]" for k in levels[:-1]]

    def _matrix(self, table, n):
        columns, names, assign = [np.ones(n)], ["mean"], [-1]
        for i, term in enumerate(self.fixed):
            block, labels = np.ones((n, 1)), [""]
            for f in term:
                base, _, power = f.partition("^")
                if base in self.factors:
                    B, lab = self._code(base, table[base])
                else:
                    x = np.asarray(table[base], float)
                    B, lab = (x ** int(power or 1))[:, None], [f]
                block = (block[:, :, None] * B[:, None, :]).reshape(n, -1)
                labels = [f"{a}:{b}".lstrip(":") for a in labels for b in lab]
            columns += list(block.T)
            names += labels
            assign += [i] * len(labels)
        return np.column_stack(columns), names, np.array(assign)

    def _indicator(self, term: str) -> np.ndarray:
        keys = ["/".join(k) for k in zip(*(_labels(self.table[f]) for f in term.split(":")))]
        return (np.array(keys)[:, None] == np.array(list(dict.fromkeys(keys)))[None, :]).astype(
            float
        )

    # --- contrasts ----------------------------------------------------------------------

    def means(self, term: str) -> tuple[list[str], np.ndarray]:
        """Rows of coefficients for the marginal means of a factor or an interaction."""
        names = term.replace(" ", "").split(":")
        if any(f not in self.factors for f in names):
            raise ValueError(f"'{term}' is not made of factors")
        used = [
            f for f in dict.fromkeys(g.split("^")[0] for t in self.fixed for g in t)
        ]  # every column in the model
        grid = [
            self.levels[f] if f in self.factors else [float(self.table[f].mean())] for f in used
        ]
        cells = list(itertools.product(*grid))
        table = {f: np.array([c[i] for c in cells]) for i, f in enumerate(used)}
        M, _, _ = self._matrix(table, len(cells))
        label = np.array([":".join(str(c[used.index(f)]) for f in names) for c in cells])
        levels = list(dict.fromkeys(label))
        return levels, np.array([M[label == k].mean(0) for k in levels])

    def contrast(self, text: str) -> np.ndarray:
        """Coefficients of 'nitrogen: high - low' or of a named column of X."""
        if ": " not in text and text in self.names:
            return np.eye(len(self.names))[self.names.index(text)]
        term, _, rest = text.rpartition(": ")
        parts = re.fullmatch(r"\s*(.+?)\s+-\s+(.+?)\s*", rest)
        if not term or not parts:
            raise ValueError(f"write a contrast as 'factor: level - level', not '{text}'")
        levels, M = self.means(term)
        for k in parts.groups():
            if k not in levels:
                raise ValueError(f"'{term}' has no level '{k}' (levels: {', '.join(levels)})")
        return M[levels.index(parts[1])] - M[levels.index(parts[2])]

    def rows(self, effect: str) -> list[tuple[str, np.ndarray]]:
        """The comparisons that belong to an effect.

        For a factor these are all pairs of levels, for an interaction all differences of
        differences. A covariate or a named column of X gives its coefficient, and
        'factor: level - level' gives this one contrast.
        """
        if ": " in effect:
            return [(effect, self.contrast(effect))]
        term = tuple(effect.replace(" ", "").split(":"))
        if term not in self.fixed:
            if effect in self.names:
                return [(effect, self.contrast(effect))]
            raise ValueError(f"'{effect}' is not in the model")
        if any(f not in self.factors for f in term):
            i = self.fixed.index(term)
            return [
                (self.names[j], np.eye(len(self.names))[j]) for j in np.where(self.assign == i)[0]
            ]
        labels, M = self.means(effect)
        cell = {k: i for i, k in enumerate(labels)}
        out = []
        for pairs in itertools.product(*(itertools.combinations(self.levels[f], 2) for f in term)):
            l = np.zeros(M.shape[1])
            for corner in itertools.product((0, 1), repeat=len(term)):
                key = ":".join(p[c] for p, c in zip(pairs, corner))
                l += (-1) ** sum(corner) * M[cell[key]]
            text = " x ".join(f"({a} - {b})" if len(term) > 1 else f"{a} - {b}" for a, b in pairs)
            out.append((f"{effect}: {text}", l))
        return out

    def effects(self) -> list[str]:
        return [":".join(t) for t in self.fixed]
