# Changelog

Versions follow [semantic versioning](https://semver.org); a new major
version may change the values returned by the estimators.

## 1.0.2

The package, the simulations and the stored results are unchanged: the
estimators return the same values as in versions 1.0.0 and 1.0.1.

* `fig_est_mc_main.pdf` (Figure 3 of the paper) is drawn with the line widths
  and the transparency of the other estimand figures (`fig_est_grid.pdf`):
  the individual potential outcomes are more visible and the dashed estimand
  curves are thinner.

## 1.0.1

Accompanies the third version of the preprint (December 2026). The package,
the simulations and the stored results are unchanged: the estimators return
the same values as in version 1.0.0.

* Two figures follow the new organization of the paper, both drawn from the
  stored results: `fig_est_mc_main.pdf` (potential outcomes, causal estimands
  and Monte-Carlo distribution of the estimators in Scenarios 1, 3 and 5)
  replaces `fig_mc_grid_main.pdf`, and `fig_phase_metrics.pdf` (phase sweep:
  estimand gap, L² error and absolute errors on the three shape metrics)
  replaces `fig_phase.pdf`.
* The figure, section and appendix numbers quoted in the README and in the
  scripts are those of the third version of the preprint.

## 1.0.0

First public release, accompanying the paper (second version of the
preprint, November 2026).

**Differences with the code behind the first version of the preprint**

The figures of the first version of the preprint (October 2026) were
produced by an earlier state of this code, which was not published. The
elastic estimators of the paper's simulations are unchanged: on the stored
results, `populational_effect`, `local_effect` with one covariate and every
causal estimand are equal bit for bit. What differs:

* `fate_drfos` cross-fits the outcome regressions on the same folds as the
  propensity score, as specified by Testa et al. (they were fitted on the
  whole sample). It raises an error when a fold leaves one arm only, or
  fewer units of an arm than coefficients of the outcome regression.
* `local_effect`: the covariates are scaled by their standard deviation in
  the whole sample for both matching directions (they were scaled by their
  standard deviation in the arm searched). No change with one covariate.
* `local_effect`: units tied at the k-th distance are all kept and weighted to account for k neighbors (Abadie and Imbens, 2006), so the estimate does not
  depend on the order of the rows. No change without ties.
* `srvf_kernel_ate`: when it chooses its ridge penalty, the alignment and
  the output kernel are computed on the 80 % of units used to fit instead of the whole dataset, as in
  the code released by Raykov et al. (all units were aligned first). The
  chosen penalty changes in a few replications only.
* `elastic_mean`: the Step 1 registration and averaging in the shape space stops on a relative change of the reference representative on which we align the curves, instead of an absolute change, so that the mean does not depend on the unit of the curves. No change for curves of order 1 (every simulation of the paper).
* `onset_time` returns `nan` for a curve whose minimum is not negative.
* `simulations/sensitivity.py`: in one replication at n = 20 an arm has two
  units, fewer than the k = 3 neighbours of the local estimator. This
  replication is left out for the local estimator and for DR-FoS, and
  stored as `nan`. DR-FoS has no value at d = 100.
* Consequence for the paper: seven simulation figures and the table of the
  sensitivity analyses differ slightly from those of the first version of
  the preprint.
