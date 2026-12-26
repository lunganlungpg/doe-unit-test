"""Worked examples. `python examples/run.py` rewrites results/ and assets/.

--quick runs small versions and does not touch the stored files.
"""

import csv
import itertools
import sys

import figstyle as fs
import numpy as np
from scipy import stats

import doeunit as d

QUICK = "--quick" in sys.argv
if QUICK:
    fs.save = lambda fig, name: fs.plt.close(fig)
    fs.table = lambda name, rows, digits=5: print(name, rows[0])

HERE = fs.ROOT / "examples" / "designs"
SIGMA = {"block": 0.5, "block:nitrogen": 0.4, "residual": 0.6}
RANDOM = ["block", "block:nitrogen"]


def split_plot(blocks=4, rates=3, varieties=4):
    rows = list(itertools.product(range(blocks), range(rates), range(varieties)))
    return {
        "block": np.array([f"b{k + 1}" for k, _, _ in rows]),
        "nitrogen": np.array([f"n{i}" for _, i, _ in rows]),
        "variety": np.array([f"v{j}" for _, _, j in rows]),
    }


def write(name, table):
    with open(HERE / f"{name}.csv", "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(table)
        out.writerows(zip(*table.values()))


def tables():
    t = split_plot()
    write("split_plot", t)
    lost = (t["nitrogen"] == "n0") & (t["variety"] == "v3")
    write("lost_plots", {k: v[~lost] for k, v in t.items()})
    write("chambers", {"temperature": ["cold"] * 20 + ["warm"] * 20,
                       "chamber": ["left"] * 20 + ["right"] * 20})  # fmt: skip
    G = np.array(list(itertools.product((-1, 1), repeat=4)))
    F = np.column_stack([G, G.prod(1)])
    write("half_fraction", {k: np.where(F[:, i] > 0, "high", "low") for i, k in enumerate("ABCDE")})


# --- mutants: which check notices which mistake? ------------------------------------------


def mutate(t, rng):
    """One random mistake in a correct split-plot plan. Returns its name and the new table."""
    t = {k: v.copy() for k, v in t.items()}
    kind = rng.choice(["lose plots", "lose a variety in one rate", "one rate per block",
                       "swap whole plots", "drop blocks", "mix up labels"])  # fmt: skip
    keep = np.ones(len(t["block"]), bool)
    if kind == "lose plots":
        keep[rng.choice(len(keep), rng.integers(4, 21), replace=False)] = False
    elif kind == "lose a variety in one rate":
        keep = ~((t["nitrogen"] == f"n{rng.integers(3)}") & (t["variety"] == f"v{rng.integers(4)}"))
    elif kind == "one rate per block":  # nitrogen can only be changed between blocks
        rate = {
            f"b{k + 1}": f"n{i}" for k, i in enumerate(rng.permutation([0, 1, 2, rng.integers(3)]))
        }
        t["nitrogen"] = np.array([rate[b] for b in t["block"]])
    elif kind == "swap whole plots":  # in some blocks one rate is given twice
        for b in rng.choice(4, rng.integers(1, 4), replace=False):
            i, j = rng.choice(3, 2, replace=False)
            t["nitrogen"][(t["block"] == f"b{b + 1}") & (t["nitrogen"] == f"n{i}")] = f"n{j}"
    elif kind == "drop blocks":
        keep = ~np.isin(
            t["block"], [f"b{k + 1}" for k in rng.choice(4, rng.integers(1, 3), replace=False)]
        )
    else:  # a tray of varieties is labelled with one name
        i, j = rng.choice(4, 2, replace=False)
        sel = (t["variety"] == f"v{i}") & (rng.random(len(keep)) < rng.uniform(0.3, 1))
        t["variety"][sel] = f"v{j}"
    return str(kind), {k: v[keep] for k, v in t.items()}


GOAL = {"nitrogen": 1.5, "variety": 0.9}  # what the experiment must be able to find


def judge(t):
    """What each check says about a table: True means that it raises the alarm."""

    def alarm(f, *args):
        try:
            f(*args)
            return False
        except d.DesignError:
            return True

    full = d.Design(t, "nitrogen * variety", RANDOM, SIGMA)
    naive = d.Design(t, "nitrogen * variety", (), {"residual": SIGMA["residual"]})
    out = {
        "rank of X": alarm(d.assert_full_rank, full),
        "estimable": alarm(d.assert_estimable, full, list(GOAL)),
        "variance inflation": alarm(d.assert_vif_below, full, 1.5),
        "power without random terms": any(
            alarm(d.assert_detects, naive, e, g) for e, g in GOAL.items()
        ),
        "error df": alarm(d.assert_error_df, full, "nitrogen", 4),
    }
    out["harmful"] = any(alarm(d.assert_detects, full, e, g) for e, g in GOAL.items())
    return out


def mutants(count):
    rng, t, seen = np.random.default_rng(1), split_plot(), []
    for _ in range(count):
        kind, m = mutate(t, rng)
        if len(set(m["nitrogen"])) < 3 or len(set(m["variety"])) < 4:
            continue  # a level disappeared completely: everybody would notice
        seen.append({"kind": kind, **judge(m)})
    return seen


# --- does the predicted power hold? -------------------------------------------------------


def reml(y, X, parts, start, steps=30):
    """Variance components of many data sets at once (rows of y), by Fisher scoring.

    Components that want to become negative stay at zero while the others are updated.
    """
    s, B = np.tile(np.asarray(start, float), (len(y), 1)), np.stack(parts)
    for _ in range(steps):
        W, C, M, P = precision(s, X, B)
        Py = np.einsum("kab,kb->ka", P, y)
        g = 0.5 * (np.einsum("ka,iab,kb->ki", Py, B, Py) - np.einsum("kab,iab->ki", P, B))
        stuck = (s <= 1e-9) & (g < 0)
        free = ~stuck
        A = M * (free[:, :, None] & free[:, None, :]) + np.eye(len(B)) * stuck[:, None, :]
        s = np.maximum(s + np.linalg.solve(A, (g * free)[..., None])[..., 0], 0.0)
        s[:, -1] = np.maximum(s[:, -1], 1e-6)
    return s


def precision(s, X, B):
    """W = V^-1, C = (X'WX)^-1, the information about the components, and P, for each row of s."""
    W = np.linalg.inv(np.einsum("ki,iab->kab", s, B))
    WX = W @ X
    C = np.linalg.inv(X.T @ WX)
    P = W - WX @ C @ WX.transpose(0, 2, 1)
    PB = P[:, None] @ B[None]
    return W, C, 0.5 * np.einsum("kiab,kjba->kij", PB, PB), P


def simulate(t, contrast, delta, trials, seed, random):
    """Share of trials in which the mixed-model t test finds the contrast (5 % level)."""
    D = d.Design(t, "nitrogen * variety", RANDOM, SIGMA)
    A = d.Design(t, "nitrogen * variety", random, {k: SIGMA[k] for k in (*random, "residual")})
    rng, hits, batch = np.random.default_rng(seed), 0, 200
    l = D.contrast(contrast)
    B = np.stack(d.Precision(A).parts)
    for _ in range(max(1, trials // batch)):
        y = np.tile(D.X @ (delta * l / (l @ l)), (batch, 1))
        y += SIGMA["residual"] * rng.normal(size=y.shape)
        for k in RANDOM:
            y += SIGMA[k] * rng.normal(size=(batch, D.Z[k].shape[1])) @ D.Z[k].T
        s = reml(y, A.X, B, [A.sigma[k] ** 2 for k in (*random, "residual")])
        W, C, M, _ = precision(s, A.X, B)
        a = W @ A.X @ C @ l
        g = np.einsum("ka,iab,kb->ki", a, B, a)
        v = C @ l @ l
        df = 2 * v**2 / np.einsum("ki,ki->k", g, np.linalg.solve(M, g[..., None])[..., 0])
        t_value = np.einsum("ka,ka->k", a, y) / v**0.5
        hits += int((2 * stats.t.sf(np.abs(t_value), np.maximum(df, 1)) < 0.05).sum())
    return hits / (batch * max(1, trials // batch))


def main():
    if not QUICK:
        tables()
    rows = []
    for name in ("split_plot", "chambers", "half_fraction", "lost_plots"):
        for check, ok, text in d.run(HERE / f"{name}.doe.toml"):
            rows.append(dict(design=name, check=check, result="pass" if ok else "fail",
                             message=text.replace("\n", " ") if not ok else ""))  # fmt: skip
    fs.table("gallery", rows)

    seen = mutants(60 if QUICK else 3000)
    harmful = [m for m in seen if m["harmful"]]
    fine = [m for m in seen if not m["harmful"]]
    print(len(seen), "mutants,", len(harmful), "harmful")
    names = [
        "rank of X",
        "estimable",
        "variance inflation",
        "power without random terms",
        "error df",
    ]
    fs.table(
        "mutants",
        [
            dict(check=k, harmful_found=100 * np.mean([m[k] for m in harmful]),
                 false_alarms=100 * np.mean([m[k] for m in fine]))
            for k in names
        ],
        3,
    )  # fmt: skip
    kinds = sorted({m["kind"] for m in seen})
    found = np.array(
        [
            [np.mean([m[k] for m in harmful if m["kind"] == q] or [np.nan]) for k in names]
            for q in kinds
        ]
    )
    fs.table("mutants_by_kind", [
        dict(mistake=q, mutants=sum(m["kind"] == q for m in seen), harmful=sum(m["kind"] == q for m in harmful),
             **{k: 100 * float(x) for k, x in zip(names, row)}) for q, row in zip(kinds, found)], 3)  # fmt: skip

    # promised power against simulated trials with REML analysis
    trials, rows = (200 if QUICK else 10000), []
    t = split_plot()
    rng = np.random.default_rng(5)
    keep = np.sort(rng.choice(48, 38, replace=False))
    for label, u in (("48 plots", t), ("38 plots left", {k: v[keep] for k, v in t.items()})):
        D = d.Design(u, "nitrogen * variety", RANDOM, SIGMA)
        p = d.Precision(D)
        for c in ("nitrogen: n0 - n1", "variety: v0 - v1"):
            l = D.contrast(c)
            m = d.detectable(p.variance(l) ** 0.5, p.df(l))
            rows.append(
                dict(
                    design=label, contrast=c, df=p.df(l), detectable=m,
                    power=100 * simulate(u, c, m, trials, 1, RANDOM),
                    false_positives=100 * simulate(u, c, 0, trials, 2, RANDOM),
                    false_positives_without_whole_plots=100 * simulate(u, c, 0, trials, 3, ["block"]),
                )
            )  # fmt: skip
    fs.table("power", rows, 3)
    figure(seen, names, kinds, found)


def figure(seen, names, kinds, found):
    fig, ax = fs.plt.subplots(1, 2, figsize=(10.5, 3.9), width_ratios=[1, 1.25])
    # error df of nitrogen while whole plots are replaced by pseudoreplicates
    r = np.arange(2, 13)
    for random, color, label in (
        ((), fs.GREY, "random terms forgotten"),
        (RANDOM, fs.BLUE, "whole plots in the model"),
    ):
        m = []
        for k in r:
            D = d.Design(
                split_plot(int(k)),
                "nitrogen * variety",
                random,
                {**{x: SIGMA[x] for x in random}, "residual": 0.6},
            )
            m.append(d.assert_detects(D, "nitrogen", 99)["nitrogen"])
        ax[0].plot(r, m, "o-", color=color, label=label, ms=4)
    ax[0].axhline(1.25, color="#444", lw=1, ls="--")
    ax[0].text(12, 1.29, "wanted: 1.25", ha="right", fontsize=9)
    ax[0].set(xlabel="blocks", ylabel="smallest detectable nitrogen effect (t/ha)", ylim=(0, 3))
    ax[0].legend()
    ax[1].imshow(np.nan_to_num(found), cmap="Blues", vmin=0, vmax=1.4, aspect="auto")
    for i, j in np.ndindex(*found.shape):
        ax[1].text(
            j,
            i,
            "–" if np.isnan(found[i, j]) else f"{100 * found[i, j]:.0f}",
            ha="center",
            va="center",
            fontsize=9,
        )
    ax[1].set_xticks(
        range(len(names)),
        ["rank\nof X", "estim-\nable", "VIF\n< 1.5", "power, random\nterms forgotten", "error\ndf"],
    )
    ax[1].set_yticks(range(len(kinds)), kinds)
    ax[1].grid(False)
    ax[1].spines[:].set_visible(False)
    ax[1].tick_params(length=0)
    ax[1].set_title("Harmful mistakes noticed by each check alone (%)", fontsize=10)
    fs.save(fig, "checks")


if __name__ == "__main__":
    main()
