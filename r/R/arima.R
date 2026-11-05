# What the ARIMA bricks share: a seasonal ARIMA fitted to a monthly series by maximum likelihood.

#' A seasonal ARIMA fitted to a monthly series
#'
#' @param x A monthly ts.
#' @param order The non-seasonal order, c(p, d, q).
#' @param seasonal The seasonal order, c(P, D, Q), over 12 months.
#' @param log Whether to fit the series' logarithm.
#' @return What stats::arima gives, with the series it was fitted on as `series`.
fit_arima <- function(x, order, seasonal, log) {
  orders <- c(order, seasonal)
  if (any(is.na(orders)) || any(orders < 0) || any(orders > 5)) {
    stop("an ARIMA order is a whole number from 0 to 5", call. = FALSE)
  }
  if (log && any(x <= 0)) {
    stop("log is TRUE, but the series has values of 0 or less: fit it without its logarithm", call. = FALSE)
  }
  y <- if (log) base::log(x) else x
  name <- sprintf("ARIMA(%s)(%s)[12]", paste(order, collapse = ","), paste(seasonal, collapse = ","))
  if (length(y) < 2 * 12 + sum(orders)) {
    stop(sprintf("%s needs more months than the series' %d", name, length(y)), call. = FALSE)
  }
  fit <- tryCatch(
    stats::arima(y, order = order, seasonal = list(order = seasonal, period = 12), method = "ML"),
    error = function(e) stop(sprintf("%s doesn't fit the series: %s", name, conditionMessage(e)), call. = FALSE)
  )
  fit$series <- y
  fit$name <- name
  fit
}
