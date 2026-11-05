#' Welch's or Student's t-test of two groups' means
#'
#' Compares a column's mean between the two groups of another, by stats::t.test: the t statistic,
#' its degrees of freedom and p-value, and the interval of the difference.
#' @param data data.frame The rows, such as datasets.table gives
#' @param value character The column of numbers to compare, such as mpg
#' @param group character The column with two groups, such as am
#' @param equal_variance logical Whether to assume the groups' variances are equal (Student's test) rather than not (Welch's)
#' @param confidence numeric The confidence level of the interval, in %, from 50 to under 100
#' @return data.frame(character, numeric)
handle <- function(data, value = "mpg", group = "am", equal_variance = FALSE, confidence = 95) {
  level <- test_confidence(confidence)
  groups <- two_groups(data, value, group)
  if (constant_groups(groups)) {
    stop(sprintf("%s doesn't vary within either group of %s: a t-test needs values that vary", value, group), call. = FALSE)
  }
  test <- tryCatch(
    stats::t.test(groups[[1]], groups[[2]], var.equal = equal_variance, conf.level = level),
    error = function(e) stop(sprintf("t.test couldn't compare %s between the groups of %s: %s", value, group, conditionMessage(e)), call. = FALSE)
  )
  names(test$estimate) <- paste("mean of", names(groups))
  test_table(test)
}

