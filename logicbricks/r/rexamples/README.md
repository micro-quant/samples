# rexamples: example bricks in R

`rexamples` is the default library's R library: bricks in R for dagboards, on base R, which webR ships, and R's recommended packages `survival`, `MASS` and `nlme`, which the app's webR host mounts.
It's an R package, which the app runs in the browser on webR, beside the Python library in `../../python/examples`.
The library has:
- R's monthly data sets and tables, such as `AirPassengers`, `mtcars` and nlme's `Orthodont`;
- time series: the STL decomposition, and seasonal ARIMA fits and forecasts with their intervals;
- generalised linear models, with the family as an input, and their analysis of deviance;
- linear mixed-effects models, by `nlme::lme`, and robust regression, by `MASS::rlm`;
- survival: Kaplan-Meier curves with the log-rank test, and Cox models with the test of their proportional hazards;
- two-sample tests: Welch's t-test and the Wilcoxon rank-sum test.

The samples that use them are in `../../../dagboards` ([the samples](../../../dagboards/README.md)): Forecast with ARIMA, Regression with R's glm, and Forecast in Python and R, where Python bricks hand R's a table and take its forecast back; Growth by child with R's nlme; and Survival in Python and R, where R's survival and Python's statsmodels analyse the same trial side by side.

## Layout

- `DESCRIPTION` and `NAMESPACE`: the package, its version and what it exports.
- `R/`: the package code the bricks share, such as `monthly_ts()`, `timeseries_frame()`, `fit_arima()` and `survival_rows()`.
- `inst/bricks/`: the bricks, a file each, whose path with dots is its module path: `inst/bricks/ts/stl.R` is `ts.stl`, which a dagboard names `rexamples.ts.stl`.
- `tests/testthat/`: the tests, a file per folder of bricks, with the package code's.

## A brick

A brick is a file that defines `handle()`, with roxygen tags that declare its inputs and outputs, as the dagboard.ai workspace's R bridge reads them:

```r
#' The seasonal decomposition of a monthly series, by STL
#'
#' @param series data.frame The months and their values, a row a month
#' @param log logical Whether to decompose the logarithm
#' @return list(trend = timeseries(numeric), seasonal = timeseries(numeric), remainder = timeseries(numeric))
handle <- function(series, log = FALSE) {
  ...
}
```

- **It calls the package code** in `R/`, which the app attaches once per worker, as `package:rexamples`.
- **It loads a recommended package** with `library()`, such as `library(survival)`, which mounts the package the first time in the app, or with `::`, as in `nlme::Orthodont`.
- **Its metadata is read when the app is built,** from its tags, without R, so the app lists the bricks and opens a sample that uses them without loading webR.
  So each default is a literal, such as `12L`, `"AirPassengers"`, `TRUE` or `NULL`, and a brick gives no `input_fixtures`.
- **Its data crosses the bridge as it is:** a table's dates are `POSIXct` in UTC, and numbers and strings keep their types.
  A time chart's series is a `data.frame` of `timestamp`, `id` and `value`, indexed by `timestamp` and `id` (`timeseries_frame()`).

## Tests

`brick("<module.path>")` gives a brick's `handle()` as a function, so a test calls it as a dagboard would:

```r
test_that("ts.stl splits AirPassengers into its trend, seasons and remainder", {
  parts <- brick("ts.stl")(brick("datasets.monthly")("AirPassengers"), log = TRUE)
  ...
})
```

The dagboard.ai workspace's library checks run every test in webR under Node, and fail on a brick no test calls:

```bash
npm run test:slow --workspace @microquant/library-checks
```

In R with testthat, `devtools::test()` runs them too.

## Rules

- **Base R and R's recommended packages only,** which webR ships or the app's webR host mounts on a brick's `library()`, such as `MASS` and `survival`.
- **Fixed data:** each brick gives the same results every day, so the samples' snapshots hold.
- **Its version** is the repo's, `settings.json`'s, which its `DESCRIPTION` carries too, and which `release/release.py bump` sets in both ([the release](../../../release/README.md)).
  Don't change it by hand.
- **What it needs** of the app's webR environment is the repo's `renv.json`, which the app reads: R's floor and the packages it loads.
  Its `DESCRIPTION`'s `Package`, `Version`, `Depends` and `Imports` agree with `settings.json` and `renv.json`, as the repo's `renv_test.py` checks.
