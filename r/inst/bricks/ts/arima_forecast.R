#' A seasonal ARIMA forecast of a monthly series, with its intervals
#'
#' Fits ARIMA(p,d,q)(P,D,Q)[12] to a monthly series, as ts.arima_fit does, and forecasts the
#' months after it, with 80% and 95% prediction intervals. Fitted on the logarithm, the forecast
#' and its intervals are taken back to the series' units, so the intervals widen with the level.
#' @param series data.frame The months and their values, a row a month, such as datasets.monthly gives
#' @param horizon integer How many months to forecast
#' @param p integer The autoregressive order
#' @param d integer How many times the series is differenced
#' @param q integer The moving average order
#' @param seasonal_p integer The seasonal autoregressive order
#' @param seasonal_d integer How many times the series is differenced over 12 months
#' @param seasonal_q integer The seasonal moving average order
#' @param log logical Whether to fit the logarithm, for a series whose swings grow with its level
#' @return list(fan = timeseries(numeric), forecast = data.frame(POSIXct, numeric, numeric, numeric, numeric, numeric))
handle <- function(series, horizon = 12L, p = 0L, d = 1L, q = 1L, seasonal_p = 0L, seasonal_d = 1L, seasonal_q = 1L, log = TRUE) {
  if (horizon < 1L || horizon > 120L) {
    stop(sprintf("horizon is %d: it should be from 1 to 120 months", horizon), call. = FALSE)
  }
  x <- monthly_ts(series)
  model <- fit_arima(x, c(p, d, q), c(seasonal_p, seasonal_d, seasonal_q), log)
  ahead <- stats::predict(model, n.ahead = horizon)
  back <- if (log) exp else identity
  bound <- function(level, sign) back(ahead$pred + sign * stats::qnorm(0.5 + level / 200) * ahead$se)
  months <- month_starts(ahead$pred)
  forecast <- data.frame(
    month = months, forecast = as.numeric(back(ahead$pred)),
    lo_80 = as.numeric(bound(80, -1)), hi_80 = as.numeric(bound(80, 1)),
    lo_95 = as.numeric(bound(95, -1)), hi_95 = as.numeric(bound(95, 1))
  )
  # The fan's forecast starts from the last month observed, so its line goes on from the series'
  last <- utils::tail(month_starts(x), 1)
  from <- utils::tail(as.numeric(x), 1)
  ahead_of <- function(id, values) data.frame(timestamp = c(last, months), id = id, value = c(from, values))
  fan <- rbind(
    data.frame(timestamp = month_starts(x), id = "Observed.main", value = as.numeric(x)),
    ahead_of("Forecast.main", forecast$forecast),
    ahead_of("Forecast.up80", forecast$hi_80), ahead_of("Forecast.down80", forecast$lo_80),
    ahead_of("Forecast.up95", forecast$hi_95), ahead_of("Forecast.down95", forecast$lo_95)
  )
  attr(fan, "index") <- c("timestamp", "id")
  list(fan = fan, forecast = forecast)
}
