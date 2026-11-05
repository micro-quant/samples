#' The seasonal decomposition of a monthly series, by STL
#'
#' Splits a monthly series into its trend, its seasonal cycle and what's left, by Loess (STL,
#' Cleveland and others, 1990), over the range a viewer selected on a time chart, or all of it.
#' @param series data.frame The months and their values, a row a month, such as datasets.monthly gives
#' @param selected timeseries(numeric) A time chart's Selected Range, whose first and last months bound the window: the whole series when nothing is selected
#' @param seasonal_window integer How many years the seasonal cycle is smoothed over, odd and 7 or more: 0, the default, for a cycle that doesn't change
#' @param log logical Whether to decompose the logarithm, for a cycle that grows with the level, as the sum's parts are then factors
#' @param robust logical Whether to fit robustly, so that outliers go to the remainder
#' @return list(trend = timeseries(numeric), seasonal = timeseries(numeric), remainder = timeseries(numeric))
handle <- function(series, selected = NULL, seasonal_window = 0L, log = FALSE, robust = FALSE) {
  x <- monthly_ts(series)
  span <- selected_span(selected)
  if (!is.null(span)) {
    months <- month_starts(x)
    keep <- which(months >= span[[1]] & months <= span[[2]])
    if (length(keep) < 24) {
      stop("the range selected has fewer than 24 months: STL needs two years or more", call. = FALSE)
    }
    x <- stats::window(x, start = stats::time(x)[[min(keep)]], end = stats::time(x)[[max(keep)]])
  }
  if (length(x) < 24) {
    stop("series has fewer than 24 months: STL needs two years or more", call. = FALSE)
  }
  if (log && any(x <= 0)) {
    stop("log is TRUE, but the series has values of 0 or less", call. = FALSE)
  }
  window <- if (seasonal_window == 0L) "periodic" else seasonal_window
  if (!identical(window, "periodic") && (seasonal_window < 7L || seasonal_window %% 2L == 0L)) {
    stop(sprintf("seasonal_window is %d: it should be 0, or odd and 7 or more", seasonal_window), call. = FALSE)
  }
  y <- if (log) base::log(x) else x
  parts <- stats::stl(y, s.window = window, robust = robust)$time.series
  back <- if (log) exp else identity
  list(
    trend = timeseries_frame(Observed = x, Trend = back(parts[, "trend"])),
    seasonal = timeseries_frame(Seasonal = parts[, "seasonal"]),
    remainder = timeseries_frame(Remainder = parts[, "remainder"])
  )
}
