test_that("monthly_ts reads a table of months in any order, and refuses a gap", {
  months <- as.POSIXct(c("2024-03-01", "2024-01-01", "2024-02-01"), tz = "UTC")
  x <- monthly_ts(data.frame(month = months, sales = c(3, 1, 2)))
  expect_equal(as.numeric(x), c(1, 2, 3))
  expect_equal(stats::start(x), c(2024, 1))
  expect_equal(stats::frequency(x), 12)
  dates <- data.frame(value = c(5, 6), day = as.Date(c("2023-12-15", "2024-01-15")))
  expect_equal(stats::start(monthly_ts(dates)), c(2023, 12))
  expect_error(monthly_ts(data.frame(month = months[-3], sales = 1:2)), "isn't monthly")
  expect_error(monthly_ts(data.frame(sales = 1:3)), "no column of dates")
  expect_error(monthly_ts(data.frame(month = months, sales = c(1, NA, 3))), "no value")
})

test_that("timeseries_frame and month_starts give each month's first day at midnight UTC", {
  x <- stats::ts(1:14, start = c(2023, 11), frequency = 12)
  expect_equal(format(month_starts(x)[c(1, 3, 14)], "%Y-%m-%d %H:%M", tz = "UTC"), c("2023-11-01 00:00", "2024-01-01 00:00", "2024-12-01 00:00"))
  frame <- timeseries_frame(A = x, B = x * 2)
  expect_equal(attr(frame, "index"), c("timestamp", "id"))
  expect_equal(unique(frame$id), c("A", "B"))
  expect_equal(nrow(frame), 28)
})

test_that("selected_span gives a Selected Range's first and last times, or NULL", {
  expect_null(selected_span(NULL))
  selected <- data.frame(timestamp = as.POSIXct(c("2020-05-01", "2020-01-01"), tz = "UTC"), id = "a", value = 1:2)
  expect_equal(format(selected_span(selected), tz = "UTC"), c("2020-01-01", "2020-05-01"))
})

test_that("points_frame gives a Regression Chart's points a day apart from 2000-01-01", {
  frame <- points_frame(c(3, 4), "a", c(1, 3))
  expect_equal(attr(frame, "index"), c("timestamp", "id"))
  expect_equal(format(frame$timestamp, "%Y-%m-%d", tz = "UTC"), c("2000-01-01", "2000-01-03"))
  expect_equal(frame$id, c("a", "a"))
})
