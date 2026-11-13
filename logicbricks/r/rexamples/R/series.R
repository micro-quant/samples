# What the time series bricks share: a monthly series between a data.frame and R's ts, and a ts as
# the long table of (timestamp, id, value) rows that the app's time charts draw.

#' A monthly series as a ts
#'
#' The series in a table with a column of dates, Date or POSIXct, first among its columns or its
#' index, and a column of numbers: one row a month, with none missing, in any order.
#'
#' @param series A data.frame.
#' @param value The column of numbers, or "" for the first after the dates.
#' @param what What the error messages call the table.
#' @return A ts of frequency 12 from the first month.
monthly_ts <- function(series, value = "", what = "series") {
  if (!is.data.frame(series) || nrow(series) == 0) {
    stop(sprintf("%s is empty: it needs a table with a column of months and one of numbers", what), call. = FALSE)
  }
  is_time <- vapply(series, function(column) inherits(column, c("Date", "POSIXct")), TRUE)
  if (!any(is_time)) {
    stop(sprintf("%s has no column of dates: its columns are %s", what, paste(names(series), collapse = ", ")), call. = FALSE)
  }
  time <- series[[which(is_time)[[1]]]]
  if (value == "") {
    numbers <- names(series)[vapply(series, is.numeric, TRUE) & !is_time]
    if (length(numbers) == 0) {
      stop(sprintf("%s has no column of numbers: its columns are %s", what, paste(names(series), collapse = ", ")), call. = FALSE)
    }
    value <- numbers[[1]]
  } else if (!(value %in% names(series))) {
    stop(sprintf("%s has no column %s: its columns are %s", what, value, paste(names(series), collapse = ", ")), call. = FALSE)
  }
  order <- order(time)
  months <- as.POSIXlt(time[order], tz = "UTC")
  index <- (months$year + 1900) * 12 + months$mon
  if (anyDuplicated(index) || any(diff(index) != 1)) {
    stop(sprintf("%s isn't monthly: it needs one row a month, with no month missing or repeated", what), call. = FALSE)
  }
  values <- as.numeric(series[[value]][order])
  if (anyNA(values)) {
    stop(sprintf("%s has months with no value: fill them first", what), call. = FALSE)
  }
  stats::ts(values, start = c(months$year[[1]] + 1900, months$mon[[1]] + 1), frequency = 12)
}

#' The first day of each month of a monthly ts, at midnight UTC
#'
#' @param x A ts of frequency 12.
#' @return A POSIXct vector.
month_starts <- function(x) {
  t <- as.numeric(stats::time(x))
  year <- floor(t + 1e-6)
  month <- round((t - year) * 12) + 1
  as.POSIXct(sprintf("%04d-%02d-01", as.integer(year), as.integer(month)), tz = "UTC")
}

#' Monthly series as a timeseries for the app's time charts
#'
#' @param ... Each monthly ts, named by its id.
#' @return A data.frame of timestamp, id and value, indexed by timestamp and id.
timeseries_frame <- function(...) {
  parts <- list(...)
  frames <- Map(function(x, id) data.frame(timestamp = month_starts(x), id = id, value = as.numeric(x)), parts, names(parts))
  frame <- do.call(rbind, unname(frames))
  rownames(frame) <- NULL
  attr(frame, "index") <- c("timestamp", "id")
  frame
}

#' The first and last times of a time chart's Selected Range
#'
#' @param selected The range a viewer selected, a series indexed by timestamp and id, or NULL.
#' @return The two times, as POSIXct, or NULL when nothing is selected.
selected_span <- function(selected) {
  if (is.null(selected) || !is.data.frame(selected) || nrow(selected) == 0) {
    return(NULL)
  }
  is_time <- vapply(selected, function(column) inherits(column, c("Date", "POSIXct")), TRUE)
  if (!any(is_time)) {
    return(NULL)
  }
  time <- as.POSIXct(selected[[which(is_time)[[1]]]], tz = "UTC")
  range(time)
}

#' Points for a Regression Chart, which pairs its X and Y by timestamp and id
#'
#' @param values The values.
#' @param id Each value's id, or one for all.
#' @param at Each value's place, from 1: the timestamps are one a day from 2000-01-01, which only
#'   pair the values with others at the same places.
#' @return A data.frame of timestamp, id and value, indexed by timestamp and id.
points_frame <- function(values, id, at = seq_along(values)) {
  frame <- data.frame(
    timestamp = as.POSIXct("2000-01-01", tz = "UTC") + (at - 1) * 86400,
    id = rep_len(id, length(values)), value = as.numeric(values)
  )
  attr(frame, "index") <- c("timestamp", "id")
  frame
}
