# Methods

## Model

$$y = X\beta + \sum_i Z_i u_i + e, \qquad V = \sum_i \sigma_i^2 Z_i Z_i^\top + \sigma^2 I$$

$X$ and the incidence matrices $Z_i$ follow from the design table, the $\sigma_i$ are expected values. Factors use deviation coding, so that balanced factorials have orthogonal terms. A comparison of levels is a row vector $\ell$: the difference of two marginal means, averaged with equal weights over the levels of the other factors. The comparisons of an interaction are all differences of differences.

## Rank, estimability and aliases

The singular value decomposition of $X$ gives a basis $N$ of its null space. $\ell^\top\beta$ is estimable if and only if $N^\top\ell = 0$: a change of $\beta$ that cannot be seen in $X\beta$ must not change $\ell^\top\beta$ either. The dependencies are printed after reducing $N$ to echelon form, with the largest interaction on the left side, as in `C:D = A:B`.

If effects $X_2\beta_2$ are left out of the model, the fitted coefficients have the expectation

$$\operatorname{E}(\hat\beta) = \beta + A\beta_2, \qquad A = (X^\top X)^- X^\top X_2 .$$

`assert_not_aliased` checks $A$, except for the row of the mean.

**Variance inflation.** For a term with columns $X_1$ and all other columns $X_2$, with correlation matrices $R_{11}, R_{22}, R$, the generalised inflation is $\det R_{11}\det R_{22}/\det R$. It is reported to the power $1/\mathrm{df}$. For a single column this is the usual $1/(1-R^2)$.

## Error degrees of freedom

With $C = (X^\top V^{-1}X)^-$ and $P = V^{-1} - V^{-1}XCX^\top V^{-1}$, a comparison has the variance $v = \ell^\top C\ell$. Its derivative with respect to the component $i$ is

$$g_i = a^\top Z_iZ_i^\top a, \qquad a = V^{-1}XC\ell ,$$

and the expected information of residual likelihood about the components is $M_{ij} = \tfrac12\operatorname{tr}(PZ_iZ_i^\top PZ_jZ_j^\top)$. Satterthwaite's degrees of freedom are

$$\mathrm{df} = \frac{2v^2}{g^\top M^{-1} g} .$$

In a balanced split plot this gives exactly the textbook values, whatever the variances are, because one mean square estimates $v$. For two groups with unequal variances it gives Welch's formula. Both are tests in this repository.

**Zero degrees of freedom.** $M$ can be singular. If $g$ lies in the column space of $M$, the variance $v$ can still be estimated, and a generalised inverse is used. If not, $v$ contains a component about which the residuals say nothing, for example the variance between chambers when each temperature has one chamber. Then there is no valid test, and the function returns 0. Software that fits such data anyway sets this component to zero and reports a small p value.

## Detectable difference

The smallest $\delta$ with

$$\Pr\left(|T_{\mathrm{df}}(\delta/\sqrt v)| > t_{\mathrm{df},\thinspace 1-\alpha/2}\right) = 1-\beta ,$$

where $T$ has a noncentral t distribution. For an effect with several comparisons the worst one counts. No correction for multiple comparisons is made; pass a smaller `alpha` if you need one. The web page integrates the same probability numerically.

## The mistakes

Six kinds of mistakes are applied to a split plot with 4 blocks, 3 rates and 4 varieties: 4 to 20 random plots lost, one variety lost at one rate, nitrogen applied to whole blocks, a rate given twice in some blocks, one or two blocks dropped, and labels of varieties mixed up. Mutants in which a level disappears completely are skipped. A mutant is harmful if some comparison of nitrogen needs a true difference above 1.5, or some comparison of varieties one above 0.9, to be found with 80 % power. The intact design needs 1.19 and 0.71.

## Simulation

Data are drawn from the planned model. The variance components are estimated by Fisher scoring of the residual likelihood with components held at zero when they want to become negative. Test and degrees of freedom use the estimates, as an analyst would do. Holding components at zero makes the nitrogen test slightly conservative (4.3 to 4.4 % instead of 5 %).

## Checks

- Degrees of freedom of three split plots, and Welch's formula.
- Estimability against the projection $X^+X\ell = \ell$ for 200 random matrices; printed relations are evaluated and must hold.
- The t test: detectable difference against the noncentral distribution, against 20 000 simulated tests and, in R, against `power.t.test`.
- Python and R give the same number for the same split plot.
- The pytest plugin and the command line are run on a passing and on a failing specification.
