cars <- function() brick("datasets.table")("mtcars")

test_that("stats.t_test compares mpg between automatic and manual cars, as Welch's test", {
  table <- brick("stats.t_test")(cars())
  reference <- stats::t.test(mtcars$mpg[mtcars$am == 0], mtcars$mpg[mtcars$am == 1])
  value <- function(measure) table$value[table$measure == measure]
  expect_equal(value("statistic"), unname(reference$statistic), tolerance = 1e-10)
  expect_equal(value("df"), unname(reference$parameter), tolerance = 1e-10)
  expect_equal(value("p_value"), reference$p.value, tolerance = 1e-10)
  expect_equal(value("mean of 0"), 17.147368, tolerance = 1e-6)
  expect_equal(value("ci_high"), reference$conf.int[[2]], tolerance = 1e-10)
  student <- brick("stats.t_test")(cars(), equal_variance = TRUE, confidence = 90)
  expect_equal(student$value[student$measure == "df"], 30)
  expect_error(brick("stats.t_test")(cars(), group = "gear"), "has 3 groups")
})

test_that("stats.wilcox compares mpg between automatic and manual cars without assuming normality", {
  table <- brick("stats.wilcox")(cars())
  reference <- suppressWarnings(stats::wilcox.test(mtcars$mpg[mtcars$am == 0], mtcars$mpg[mtcars$am == 1], conf.int = TRUE, exact = FALSE))
  value <- function(measure) table$value[table$measure == measure]
  expect_equal(value("statistic"), unname(reference$statistic))
  expect_equal(value("p_value"), reference$p.value, tolerance = 1e-10)
  expect_equal(value("median of 1"), 22.8)
  expect_lt(value("p_value"), 0.01)
  expect_error(brick("stats.wilcox")(cars(), value = "price"), "no column price")
})

test_that("stats.t_test and stats.wilcox refuse a confidence that isn't a % from 50 to under 100", {
  for (path in c("stats.t_test", "stats.wilcox")) {
    for (confidence in list(0, 0.95, 100, 150, -5)) {
      expect_error(brick(path)(cars(), confidence = confidence), sprintf("^confidence is %s: give a %% from 50 to under 100, such as 95$", confidence))
    }
    expect_error(brick(path)(cars(), confidence = NA), "^confidence is empty: give a %")
    expect_error(brick(path)(cars(), confidence = "high"), "^confidence is high: give a %")
    expect_equal(brick(path)(cars(), confidence = 50)$measure, brick(path)(cars())$measure)
  }
  table <- brick("stats.t_test")(cars(), confidence = 99.9)
  reference <- stats::t.test(mtcars$mpg[mtcars$am == 0], mtcars$mpg[mtcars$am == 1], conf.level = 0.999)
  expect_equal(table$value[table$measure == "ci_low"], reference$conf.int[[1]], tolerance = 1e-10)
})

# Two groups, a and b, of the values given
two <- function(a, b) data.frame(mpg = c(a, b), am = rep(c("a", "b"), c(length(a), length(b))))

test_that("stats.t_test and stats.wilcox refuse a column of text, and a group of fewer than two values", {
  for (path in c("stats.t_test", "stats.wilcox")) {
    expect_error(brick(path)(cars(), value = "car"), "^car isn't a column of numbers, such as Mazda RX4: the test compares numbers")
    expect_error(brick(path)(two(c(21, 22), 30)), "^the group b of am has 1 value of mpg: the test needs two or more in each group$")
    expect_error(brick(path)(two(c(21, 22), c(30, NA))), "the group b of am has 1 value of mpg")
  }
  # Text of numbers, as Python's tables can give a column, is read as numbers, and an empty one as missing
  text <- two(c("21", "22", "25"), c("30", "", "28", "33"))
  numbers <- two(c(21, 22, 25), c(30, NA, 28, 33))
  expect_equal(brick("stats.t_test")(text), brick("stats.t_test")(numbers))
  expect_equal(brick("stats.wilcox")(text), brick("stats.wilcox")(numbers))
})

test_that("stats.t_test and stats.wilcox say when the groups' values don't vary", {
  expect_error(brick("stats.t_test")(two(c(1, 1), c(1, 1))), "^mpg doesn't vary within either group of am: a t-test needs values that vary$")
  expect_error(brick("stats.t_test")(two(c(3, 3), c(5, 5)), equal_variance = TRUE), "doesn't vary within either group")
  for (values in list(list(c(3, 3), c(5, 5)), list(c(1, 1, 1), c(2, 2, 2)), list(c(1, 1), c(1, 1)))) {
    expect_error(brick("stats.wilcox")(two(values[[1]], values[[2]])), "^mpg is constant within each group of am: the rank-sum test's interval needs values that vary$")
  }
  # One constant group is enough for both tests
  table <- brick("stats.t_test")(two(c(3, 3, 3), c(5, 6, 8)))
  expect_equal(table$value[table$measure == "mean of b"], 19 / 3)
  table <- brick("stats.wilcox")(two(c(3, 3, 3), c(5, 6, 8)))
  expect_equal(table$value[table$measure == "median of b"], 6)
})
