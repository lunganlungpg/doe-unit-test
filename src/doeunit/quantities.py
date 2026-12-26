"""The numbers behind the checks. All of them exist before any data do."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy import optimize, stats

from .design import Design

TOL = 1e-8


def rank(X: np.ndarray) -> int:
    s = np.linalg.svd(X, compute_uv=False)
    return int((s > TOL * max(X.shape) * s[0]).sum()) if s.size and s[0] > 0 else 0


def null_space(X: np.ndarray) -> np.ndarray:
    """Rows span the combinations of coefficients that leave X b unchanged."""
    _, s, V = np.linalg.svd(X, full_matrices=True)
    return V[rank(X) :]


def relations(X: np.ndarray, names: list[str]) -> list[str]:
    """The dependencies between columns of X in words, such as 'C = A:B'."""
    N, out, row = null_space(X).copy(), [], 0
    for col in range(X.shape[1] - 1, -1, -1):  # solve for the last columns first
        if row == len(N):
            break
        p = row + int(np.argmax(np.abs(N[row:, col])))
        if abs(N[p, col]) < 1e-6:
            continue
        N[[row, p]] = N[[p, row]]
        N[row] /= N[row, col]
        others = np.arange(len(N)) != row
        N[others] -= np.outer(N[others, col], N[row])
        row += 1
    for r in N:
        lead = int(np.max(np.where(np.abs(r) > 1e-6)[0]))
        text = ""
        for j in np.where(np.abs(r[:lead]) > 1e-6)[0]:
            f = Fraction(-r[j] / r[lead]).limit_denominator(1000)
            size = "" if abs(f) == 1 else f"{abs(f)} "
            text += (" - " if f < 0 else " + " if text else "") + size + names[j]
        out.append(f"{names[lead]} ={' ' if not text.startswith(' ') else ''}{text or '0'}")
    return out


def is_estimable(X: np.ndarray, l: np.ndarray) -> bool:
    """l'b is estimable if and only if l is orthogonal to the null space of X."""
    N = null_space(X)
    return bool(np.all(np.abs(N @ l) <= 1e-7 * max(1.0, np.linalg.norm(l))))


def inflation(d: Design) -> dict[str, float]:
    """Variance inflation of each term, GVIF^(1/df). For one column it is the usual VIF."""
    X = d.X[:, d.assign >= 0] if np.any(d.assign < 0) else d.X
    assign = d.assign[d.assign >= 0]
    X = X - X.mean(0)
    size = np.sqrt((X**2).sum(0))
    if rank(X) < X.shape[1] or np.any(size == 0):
        return {t: np.inf for t in d.effects()}
    R = (X / size).T @ (X / size)
    logdet = lambda A: np.linalg.slogdet(A)[1] if A.size else 0.0  # noqa: E731
    out = {}
    for i, t in enumerate(d.effects()):
        a = assign == i
        gvif = np.exp(logdet(R[np.ix_(a, a)]) + logdet(R[np.ix_(~a, ~a)]) - logdet(R))
        out[t] = float(gvif ** (1 / a.sum()))
    return out


def alias_matrix(d: Design, omitted: str) -> tuple[np.ndarray, list[str], list[str]]:
    """Bias of the fitted coefficients for each unit of the omitted ones: (X'X)^- X'X2."""
    full = Design(d.table, " + ".join([*d.effects(), omitted]), factors=sorted(d.factors))
    extra = [j for j, a in enumerate(full.assign) if a >= 0 and full.fixed[a] not in d.fixed]
    names = [full.names[j] for j in extra]
    return np.linalg.pinv(d.X) @ full.X[:, extra], d.names, names


def covariance(d: Design) -> tuple[np.ndarray, list[np.ndarray]]:
    parts = [Z @ Z.T for Z in d.Z.values()] + [np.eye(d.n)]
    sd = [d.sigma[k] for k in (*d.Z, "residual")]
    return sum(s**2 * P for s, P in zip(sd, parts)), parts


class Precision:
    """Variances and denominator degrees of freedom of contrasts under the planned model."""

    def __init__(self, d: Design):
        V, self.parts = covariance(d)
        self.W = np.linalg.inv(V)
        self.X = d.X
        self.C = np.linalg.pinv(d.X.T @ self.W @ d.X, rcond=1e-11, hermitian=True)
        self.P = self.W - self.W @ d.X @ self.C @ d.X.T @ self.W
        PV = [self.P @ B for B in self.parts]
        # expected information about the variance components from residual likelihood
        self.M = 0.5 * np.array([[np.sum(a * b.T) for b in PV] for a in PV])
        self.scale = np.array([d.sigma[k] ** 2 for k in (*d.Z, "residual")])

    def variance(self, l: np.ndarray) -> float:
        return float(l @ self.C @ l)

    def df(self, l: np.ndarray) -> float:
        """Satterthwaite degrees of freedom at the planned variances.

        Zero means that the variance of the contrast needs a component that the design
        cannot estimate. Then no valid test exists, whatever the software prints.
        """
        a = self.W @ self.X @ self.C @ l
        g = np.array([a @ B @ a for B in self.parts])
        s = np.where(self.scale > 0, self.scale, 1.0)  # relative components: well scaled
        M, g = self.M * np.outer(s, s), g * s
        w, U = np.linalg.eigh(M)
        keep = w > 1e-9 * w[-1]
        h = U.T @ g
        if np.any(np.abs(h[~keep]) > 1e-6 * np.linalg.norm(g)):
            return 0.0
        return float(2 * self.variance(l) ** 2 / np.sum(h[keep] ** 2 / w[keep]))

    def identifiable(self) -> bool:
        s = np.where(self.scale > 0, self.scale, 1.0)
        w = np.linalg.eigvalsh(self.M * np.outer(s, s))
        return bool(w[0] > 1e-9 * w[-1])


def power(delta: float, se: float, df: float, alpha: float = 0.05) -> float:
    """Power of the two-sided t test."""
    if df <= 0:
        return 0.0
    t = stats.t.ppf(1 - alpha / 2, df)
    nc = abs(delta) / se
    p = stats.nct.sf(t, df, nc) + stats.nct.cdf(-t, df, nc)
    return float(p) if np.isfinite(p) else float(stats.norm.sf(t - nc))


def detectable(se: float, df: float, alpha: float = 0.05, goal: float = 0.8) -> float:
    """Smallest difference that is found with the given power."""
    if df <= 0 or not np.isfinite(se):
        return float("inf")
    hi = 10.0
    while power(hi, 1.0, df, alpha) < goal:
        hi *= 2
        if hi > 1e7:
            return float("inf")
    return float(se * optimize.brentq(lambda x: power(x, 1.0, df, alpha) - goal, 0.0, hi))


def components(first, second) -> list[list[str]]:
    """Connected groups of the levels of two factors that occur together."""
    parent: dict = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    for a, b in zip(first, second):
        parent[find(("a", str(a)))] = find(("b", str(b)))
    groups: dict = {}
    for x in list(parent):
        if x[0] == "a":
            groups.setdefault(find(x), []).append(x[1])
    return sorted(groups.values(), key=len, reverse=True)
