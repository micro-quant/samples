air <- function() brick("datasets.monthly")("AirPassengers")

test_that("ts.stl splits AirPassengers' logarithm into parts that multiply back to it", {
  parts <- brick("ts.stl")(air(), log = TRUE)
  expect_named(parts, c("trend", "seasonal", "remainder"))
  trend <- parts$trend
  expect_equal(unique(trend$id), c("Observed", "Trend"))
  observed <- trend$value[trend$id == "Observed"]
  product <- trend$value[trend$id == "Trend"] * exp(parts$seasonal$value) * exp(parts$remainder$value)
  expect_equal(product, observed, tolerance = 1e-8)
  # The cycle peaks in July, the summer's travel
  july <- as.POSIXlt(parts$seasonal$timestamp)$mon == 6
  expect_true(all(parts$seasonal$value[july] == max(parts$seasonal$value)))
})

test_that("ts.stl decomposes the range selected, and needs two years", {
  selected <- data.frame(timestamp = as.POSIXct(c("1955-01-01", "1959-12-01"), tz = "UTC"), id = "Observed", value = 0)
  parts <- brick("ts.stl")(air(), selected = selected, seasonal_window = 7L)
  expect_equal(nrow(parts$seasonal), 60)
  expect_equal(format(min(parts$seasonal$timestamp), tz = "UTC"), "1955-01-01")
  short <- data.frame(timestamp = as.POSIXct(c("1955-01-01", "1955-12-01"), tz = "UTC"), id = "Observed", value = 0)
  expect_error(brick("ts.stl")(air(), selected = short), "fewer than 24 months")
  expect_error(brick("ts.stl")(air(), seasonal_window = 6L), "odd and 7 or more")
})

test_that("ts.arima_fit fits the airline model, Box and Jenkins' ARIMA(0,1,1)(0,1,1)[12] on the logarithm", {
  fit <- brick("ts.arima_fit")(air())
  expect_equal(fit$coefficients$term, c("ma1", "sma1"))
  expect_equal(fit$coefficients$estimate, c(-0.4018, -0.5569), tolerance = 1e-3)
  expect_true(all(fit$coefficients$p_value < 0.001))
  expect_equal(fit$fit$value[fit$fit$measure == "AIC"], -483.4, tolerance = 1e-3)
  fitted <- fit$fitted$value[fit$fitted$id == "Fitted"]
  observed <- fit$fitted$value[fit$fitted$id == "Observed"]
  expect_lt(mean(abs(fitted - observed)[-(1:13)] / observed[-(1:13)]), 0.05)
  expect_error(brick("ts.arima_fit")(air(), p = 7L), "from 0 to 5")
})

test_that("ts.arima_forecast forecasts a year with intervals, the 95% one around the 80% one", {
  ahead <- brick("ts.arima_forecast")(air(), horizon = 12L)
  forecast <- ahead$forecast
  expect_equal(nrow(forecast), 12)
  expect_equal(format(forecast$month[[1]], tz = "UTC"), "1961-01-01")
  expect_equal(forecast$forecast[1:3], exp(c(6.110186, 6.053775, 6.171715)), tolerance = 1e-5)
  expect_true(all(forecast$lo_95 < forecast$lo_80 & forecast$lo_80 < forecast$forecast))
  expect_true(all(forecast$forecast < forecast$hi_80 & forecast$hi_80 < forecast$hi_95))
  fan <- ahead$fan
  expect_equal(attr(fan, "index"), c("timestamp", "id"))
  expect_setequal(unique(fan$id), c("Observed.main", "Forecast.main", "Forecast.up80", "Forecast.down80", "Forecast.up95", "Forecast.down95"))
  # The forecast's line starts at the last month observed
  start <- fan[fan$id == "Forecast.main", ][1, ]
  expect_equal(format(start$timestamp, tz = "UTC"), "1960-12-01")
  expect_equal(start$value, 432)
  expect_error(brick("ts.arima_forecast")(air(), horizon = 0L), "from 1 to 120")
})

test_that("ts.arima_forecast refuses the logarithm of a series that reaches 0", {
  months <- seq(as.POSIXct("2020-01-01", tz = "UTC"), by = "month", length.out = 36)
  zero <- data.frame(month = months, value = c(0, seq_len(35)))
  expect_error(brick("ts.arima_forecast")(zero), "values of 0 or less")
})
