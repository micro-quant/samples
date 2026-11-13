#' A seasonal ARIMA model of a monthly series
#'
#' Fits ARIMA(p,d,q)(P,D,Q)[12] to a monthly series by maximum likelihood, with stats::arima: its
#' coefficients with their standard errors and p-values, how well it fits, and the series against
#' the model's one-month-ahead predictions.
#' @param series data.frame The months and their values, a row a month, such as datasets.monthly gives
#' @param p integer The autoregressive order
#' @param d integer How many times the series is differenced
#' @param q integer The moving average order
#' @param seasonal_p integer The seasonal autoregressive order
#' @param seasonal_d integer How many times the series is differenced over 12 months
#' @param seasonal_q integer The seasonal moving average order
#' @param log logical Whether to fit the logarithm, for a series whose swings grow with its level
#' @return list(coefficients = data.frame(character, numeric, numeric, numeric, numeric), fit = data.frame(character, numeric), fitted = timeseries(numeric))
handle <- function(series, p = 0L, d = 1L, q = 1L, seasonal_p = 0L, seasonal_d = 1L, seasonal_q = 1L, log = TRUE) {
  x <- monthly_ts(series)
  model <- fit_arima(x, c(p, d, q), c(seasonal_p, seasonal_d, seasonal_q), log)
  estimate <- model$coef
  error <- sqrt(diag(model$var.coef))
  z <- estimate / error
  coefficients <- data.frame(
    term = names(estimate), estimate = unname(estimate), std_error = unname(error),
    z = unname(z), p_value = unname(2 * stats::pnorm(-abs(z)))
  )
  fit <- data.frame(
    measure = c("observations", "log-likelihood", "AIC", "BIC", "sigma^2"),
    value = c(model$nobs, model$loglik, model$aic, stats::BIC(model), model$sigma2)
  )
  predicted <- model$series - stats::residuals(model)
  back <- if (log) exp else identity
  list(coefficients = coefficients, fit = fit, fitted = timeseries_frame(Observed = x, Fitted = back(predicted)))
}
