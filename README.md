![doe-unit-test](assets/banner.svg)

[![tests](https://github.com/lunganlungpg/doe-unit-test/actions/workflows/tests.yml/badge.svg)](https://github.com/lunganlungpg/doe-unit-test/actions/workflows/tests.yml)

An experiment can be tested before it starts. Its table already decides which comparisons can be estimated, against which error they are tested and how large a difference has to be to be seen. `doe-unit-test` turns these facts into assertions for Python, R, pytest, the command line and GitHub Actions.

**[Break a trial in the browser](https://lunganlungpg.github.io/doe-unit-test/)** · [Maths](docs/methods.md)

![Detectable effects, and which check notices which mistake](assets/checks.svg)

## Quick start

```bash
git clone https://github.com/lunganlungpg/doe-unit-test
cd doe-unit-test
pip install -e ".[dev]"
doe-check examples/designs/*.doe.toml   # two of these four designs are broken on purpose
pytest
```

**Without code.** Put a file such as `trial.doe.toml` next to your design table. `doe-check trial.doe.toml` runs it, and pytest collects it by itself: every line becomes one test.

```toml
design = "split_plot.csv"
fixed = "nitrogen * variety"
random = ["block", "block:nitrogen"]     # nitrogen sits on whole plots

[sigma]                                  # expected standard deviations
block = 0.5
"block:nitrogen" = 0.4
residual = 0.6

[check]
estimable = true
not_aliased = []                         # effects you leave out of the model
[check.error_df]
nitrogen = 6
[check.detects]                          # differences to find with 80 % power
nitrogen = 1.25
```

**In Python**, with a table or with your own matrices:

```python
import doeunit as d

table = d.read_table("examples/designs/chambers.csv")  # 20 pots in each of 2 chambers
plan = d.Design(table, "temperature", random=["chamber"])
d.assert_estimable(plan)
d.assert_error_df(plan, "temperature", at_least=5)
# DesignError: temperature: cold - warm has 0 error degrees of freedom < 5;
# its error variance cannot be estimated

own = d.Design.from_matrices(plan.X, plan.Z)  # any X and any incidence matrices
```

**In R**, inside or outside testthat: `R CMD INSTALL r`, then `expect_estimable(X, l)`, `expect_error_df(X, l, Z, sigma, at_least)` and `expect_detects(X, l, difference, Z, sigma)`.

**On every push:**

```yaml
- uses: actions/checkout@v7
- uses: lunganlungpg/doe-unit-test@main
  with:
    files: trials/2027.doe.toml
```

## The checks

| Assertion | Question |
| --- | --- |
| `assert_full_rank` | Are the columns of $X$ independent? If not, it prints the relation, such as `C:D = A:B`. |
| `assert_estimable` | Can every comparison of an effect be estimated? If not, it names the empty cells. |
| `assert_not_aliased` | Which fitted effects would absorb effects that are not in the model? |
| `assert_connected` | Can all treatments be compared within blocks? |
| `assert_vif_below` | Do the terms take precision from each other? |
| `assert_error_df` | How many degrees of freedom does the right error term have? Zero means pseudoreplication. |
| `assert_variances_estimable` | Can the variance components be separated? |
| `assert_detects` | Is the difference you care about found with the wanted power? |

## What came out

**Which check notices which mistake?** A correct split plot received 2942 random mistakes. 2536 of them were harmful: the trial could no longer find a nitrogen effect of 1.5 or a variety effect of 0.9.

| Check alone | Harmful mistakes noticed |
| --- | ---: |
| rank of $X$ | 28.9 % |
| estimability | 28.9 % |
| variance inflation below 1.5 | 29.8 % |
| power, with the random terms forgotten | 54.2 % |
| at least 4 error degrees of freedom for nitrogen | 41.7 % |
| power with the right error term | defines "harmful" |

- **A design matrix of full rank proves little.** "One rate per block" has a perfect rank and passes a power calculation that forgets the whole plots, yet leaves one degree of freedom for nitrogen. Seven in ten harmful mistakes pass the rank test.
- **The random terms are the test.** `assert_detects` with an honest `random` list covers all the others. The simpler checks are there to say *why* it failed.

**Do the promises hold?** 10 000 simulated trials for each line, analysed with REML and Satterthwaite's degrees of freedom:

| Trial | Comparison | Error df | Detectable | Power at that size | False positives | …if whole plots are forgotten |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 48 plots | nitrogen | 6.0 | 1.19 | 80.9 % | 4.4 % | **16.8 %** |
| 48 plots | variety | 27.0 | 0.71 | 80.2 % | 5.0 % | 2.6 % |
| 10 plots lost | nitrogen | 6.2 | 1.31 | 81.0 % | 4.3 % | **13.5 %** |
| 10 plots lost | variety | 18.0 | 0.86 | 80.7 % | 5.1 % | 3.0 % |

```mermaid
flowchart LR
  A[Design table] --> C[X and Z]
  B[Model and expected variances] --> C
  C --> D[Null space of X: rank, estimability, aliases]
  C --> E[Covariance V: error df, detectable difference]
  D --> F{Assertions}
  E --> F
  F -->|fail| G[Message that names the cause]
  F -->|pass| H[Start the experiment]
```

## Limits

- The checks believe your `random` list. If you do not tell it that pots share a chamber, no program can know.
- Power and Satterthwaite's degrees of freedom depend on the standard deviations you expect. Test a pessimistic set too.
- The model is linear with independent random effects. Repeated measures with serial correlation and counts or proportions need other tools.
- Everything is dense linear algebra. A thousand units take seconds, ten thousand are too many.

## References

- Fox, J. and Monette, G. (1992). Generalized collinearity diagnostics. *Journal of the American Statistical Association* 87, 178–183.
- Hurlbert, S. H. (1984). Pseudoreplication and the design of ecological field experiments. *Ecological Monographs* 54, 187–211.
- Satterthwaite, F. E. (1946). An approximate distribution of estimates of variance components. *Biometrics Bulletin* 2, 110–114.
- Searle, S. R. (1971). *Linear Models*. Wiley.

MIT licence. To cite, see [CITATION.cff](CITATION.cff).
