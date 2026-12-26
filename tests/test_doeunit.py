import itertools

import numpy as np
import pytest
from scipy import stats

import doeunit as d


def split_plot(r=4, a=3, b=4, random=("block", "block:nitrogen"), sd=(0.5, 0.4, 0.6)):
    rows = list(itertools.product(range(r), range(a), range(b)))
    t = {
        "block": [f"b{k}" for k, _, _ in rows],
        "nitrogen": [f"n{i}" for _, i, _ in rows],
        "variety": [f"v{j}" for _, _, j in rows],
    }
    sigma = dict(zip(random, sd)) | {"residual": sd[2]}
    return d.Design(t, "nitrogen * variety", random, sigma)


def fraction(signs, fixed, names="ABCDEFG"):
    t = {k: np.where(signs[:, i] > 0, "hi", "lo") for i, k in enumerate(names[: signs.shape[1]])}
    return d.Design(t, fixed)


G = np.array(list(itertools.product((-1, 1), repeat=3)))


def test_split_plot_degrees_of_freedom_are_the_textbook_ones():
    for r, a, b in ((4, 3, 4), (3, 2, 5), (6, 4, 3)):
        df = d.assert_error_df(split_plot(r, a, b))
        assert df["nitrogen"] == pytest.approx((r - 1) * (a - 1))
        assert df["variety"] == pytest.approx(a * (r - 1) * (b - 1))
        assert df["nitrogen:variety"] == pytest.approx(a * (r - 1) * (b - 1))


def test_degrees_of_freedom_do_not_depend_on_units():
    D = split_plot()
    big = d.Design(D.table, "nitrogen*variety", D.random, {k: 1000 * v for k, v in D.sigma.items()})
    a, b = d.assert_error_df(D), d.assert_error_df(big)
    assert all(a[k] == pytest.approx(b[k], rel=1e-6) for k in a)


def test_welch_formula_for_unequal_groups():
    # two groups, a random term inside one of them: Welch's approximation in disguise
    n1, n2, s1, s2 = 6, 9, 2.0, 1.0
    t = {"g": ["a"] * n1 + ["b"] * n2, "u": [f"u{i}" for i in range(n1)] + ["none"] * n2}
    extra = np.zeros((n1 + n2, n1))
    extra[:n1] = np.eye(n1)
    X = np.column_stack([np.ones(n1 + n2), np.array(t["g"]) == "a"])
    D = d.Design.from_matrices(X, {"extra": extra}, sigma={"extra": (s1**2 - s2**2) ** 0.5})
    v1, v2 = s1**2 / n1, s2**2 / n2
    welch = (v1 + v2) ** 2 / (v1**2 / (n1 - 1) + v2**2 / (n2 - 1))
    p = d.Precision(D)
    assert p.df(np.array([0, 1.0])) == pytest.approx(welch)
    assert p.variance(np.array([0, 1.0])) == pytest.approx(v1 + v2)


def test_pseudoreplication_is_caught():
    t = {"temp": ["cold"] * 20 + ["warm"] * 20, "chamber": ["c1"] * 20 + ["c2"] * 20}
    d.assert_full_rank(d.Design(t, "temp"))  # the matrix alone looks fine
    d.assert_error_df(d.Design(t, "temp"), "temp", 38)  # and so does the naive model
    D = d.Design(t, "temp", ["chamber"])
    with pytest.raises(d.DesignError, match="cannot be estimated"):
        d.assert_error_df(D, "temp")
    with pytest.raises(d.DesignError, match="cannot be separated"):
        d.assert_variances_estimable(D)
    with pytest.raises(d.DesignError, match="inf"):
        d.assert_detects(D, "temp", 5)


def test_aliases_of_a_half_fraction():
    F = np.column_stack([G, G.prod(1)])  # D = ABC
    D = fraction(F, "A+B+C+D")
    assert d.assert_not_aliased(D, ["A:B", "A:C", "C:D"]) == pytest.approx(0, abs=1e-12)
    with pytest.raises(d.DesignError, match=r"D is biased by \+1 x A:B:C"):
        d.assert_not_aliased(D, "A:B:C")
    with pytest.raises(d.DesignError, match="C:D = A:B"):
        d.assert_full_rank(fraction(F, "A*B + C*D"))


def test_estimability_against_the_projection():
    rng = np.random.default_rng(0)
    for _ in range(200):
        X = rng.integers(0, 2, (6, 5)).astype(float)
        l = rng.integers(-1, 2, 5).astype(float)
        H = np.linalg.pinv(X) @ X
        assert d.is_estimable(X, l) == np.allclose(H @ l, l, atol=1e-7)
        for relation in d.relations(X, list("abcde")):
            left, right = relation.split(" =")
            terms = right.replace(" - ", " + -").split(" + ")
            total = np.zeros(6)
            for term in filter(None, (x.strip() for x in terms)):
                sign = -1 if term.startswith("-") else 1
                *size, name = term.lstrip("-").split()
                w = eval(size[0]) if size else 1  # noqa: S307
                total += 0 if name == "0" else sign * w * X[:, "abcde".index(name)]
            np.testing.assert_allclose(total, X[:, "abcde".index(left)], atol=1e-8)


def test_missing_cell_makes_marginal_means_not_estimable():
    D = split_plot()
    keep = ~((D.table["nitrogen"] == "n0") & (D.table["variety"] == "v3"))
    t = {k: v[keep] for k, v in D.table.items()}
    with pytest.raises(d.DesignError, match="nitrogen: n0 - n1"):
        d.assert_estimable(d.Design(t, "nitrogen*variety", D.random), "nitrogen")
    d.assert_estimable(d.Design(t, "nitrogen+variety", D.random), "nitrogen")


def test_vif_is_the_usual_one_for_covariates():
    x = np.arange(1.0, 9)
    raw = d.Design({"x": x}, "x + x^2")
    v = d.inflation(raw)["x"]
    r = np.corrcoef(x, x**2)[0, 1]
    assert v == pytest.approx(1 / (1 - r**2))
    with pytest.raises(d.DesignError, match="inflation"):
        d.assert_vif_below(raw)
    d.assert_vif_below(d.Design({"x": x - x.mean()}, "x + x^2"))


def test_connectedness():
    t = {"variety": list("ababcdcd"), "block": list("11223344")}
    D = d.Design(t, "variety", ["block"])
    with pytest.raises(d.DesignError, match=r"a, b \| c, d"):
        d.assert_connected(D, "variety", "block")


def test_detectable_difference_matches_the_t_test():
    n, sd = 12, 1.7
    t = {"g": ["a"] * n + ["b"] * n}
    got = d.assert_detects(d.Design(t, "g", sigma={"residual": sd}), "g", 10)["g"]
    se, df = sd * (2 / n) ** 0.5, 2 * n - 2
    q = stats.t.ppf(0.975, df)
    assert stats.nct.sf(q, df, got / se) + stats.nct.cdf(-q, df, got / se) == pytest.approx(0.8)
    # simulated power at that difference
    rng = np.random.default_rng(2)
    y = rng.normal(0, sd, (20000, 2, n))
    y[:, 0] += got
    p = stats.ttest_ind(y[:, 0], y[:, 1], axis=1).pvalue
    assert np.mean(p < 0.05) == pytest.approx(0.8, abs=0.012)


def test_own_matrices_agree_with_the_formula():
    A = split_plot()
    B = d.Design.from_matrices(A.X, A.Z, A.names, A.sigma)
    l = A.contrast("nitrogen: n0 - n2")
    assert d.Precision(A).df(l) == pytest.approx(d.Precision(B).df(l))


SPEC = """
design = "trial.csv"
fixed = "nitrogen * variety"
random = ["block", "block:nitrogen"]
[sigma]
block = 0.5
"block:nitrogen" = 0.4
residual = 0.6
[check]
estimable = true
full_rank = true
vif_below = 2
[check.error_df]
nitrogen = {df}
[check.detects]
variety = 0.75
"""


@pytest.fixture
def files(tmp_path):
    t = split_plot().table
    lines = [",".join(t)] + [",".join(r) for r in zip(*t.values())]
    (tmp_path / "trial.csv").write_text("\n".join(lines) + "\n")

    def write(df):
        (tmp_path / "trial.doe.toml").write_text(SPEC.replace("{df}", str(df)))
        return tmp_path / "trial.doe.toml"

    return write


def test_specification_and_command_line(files, capsys):
    assert d.main([str(files(6))]) == 0
    assert d.main([str(files(7))]) == 1
    out = capsys.readouterr().out
    assert "FAIL  error_df[nitrogen]" in out and "6 error degrees of freedom < 7" in out
    path = files(6)
    path.write_text(path.read_text().replace("vif_below", "vif_bellow"))
    assert d.main([str(path)]) == 2


def test_pytest_collects_the_specification(files, pytester):
    good = files(6)
    pytester.path.joinpath("trial.csv").write_text(good.with_name("trial.csv").read_text())
    pytester.path.joinpath("trial.doe.toml").write_text(SPEC.replace("{df}", "7"))
    result = pytester.runpytest("-p", "doeunit.plugin")
    result.assert_outcomes(passed=6, failed=1)
    result.stdout.fnmatch_lines(["*6 error degrees of freedom < 7*"])


@pytest.mark.parametrize(
    "text,message",
    [
        ("variety,depth\na,10\nb,20\na,\nb,40\n", "line 4: 'depth' is empty"),
        ("variety,depth\na,10\n,20\n", "line 3: 'variety' is empty"),
        ("variety,depth\na,10\nb\n", "line 3: 'depth' is empty"),
        ("variety,depth\na,10\nb,NA\n", "line 3: 'depth' is a column of numbers"),
        ("variety,depth\na,10,7\n", "more cells than the header"),
    ],
)
def test_gaps_in_the_table_are_reported(tmp_path, text, message):
    """An empty cell turned a covariate into a factor, and the checks were for another model."""
    f = tmp_path / "plan.csv"
    f.write_text(text)
    with pytest.raises(ValueError, match=message):
        d.read_table(f)


def test_columns_keep_their_kind(tmp_path):
    f = tmp_path / "plan.csv"
    f.write_text("variety,depth,code\nNA,10,1\nb,2.5,x2\n")
    t = d.read_table(f)
    assert t["depth"].dtype.kind == "f" and t["depth"].tolist() == [10, 2.5]
    assert t["variety"].tolist() == ["NA", "b"] and t["code"].tolist() == ["1", "x2"]
