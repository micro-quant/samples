#' The Wilcoxon rank-sum test of two groups
#'
#' Compares a column between the two groups of another without assuming it's normal, by
#' stats::wilcox.test (the Mann-Whitney U test): the W statistic, its p-value, and the interval
#' of the location shift with its Hodges-Lehmann estimate. With ties, the p-value is the normal
#' approximation's.
#' @param data data.frame The rows, such as datasets.table gives
#' @param value character The column of numbers to compare, such as mpg
#' @param group character The column with two groups, such as am
#' @param confidence numeric The confidence level of the interval, in %, from 50 to under 100
#' @return data.frame(character, numeric)
handle <- function(data, value = "mpg", group = "am", confidence = 95) {
  level <- test_confidence(confidence)
  groups <- two_groups(data, value, group)
  if (constant_groups(groups)) {
    stop(sprintf("%s is constant within each group of %s: the rank-sum test's interval needs values that vary", value, group), call. = FALSE)
  }
  test <- tryCatch(
    suppressWarnings(stats::wilcox.test(groups[[1]], groups[[2]], conf.int = TRUE, conf.level = level, exact = FALSE)),
    error = function(e) stop(sprintf("wilcox.test couldn't compare %s between the groups of %s: %s", value, group, conditionMessage(e)), call. = FALSE)
  )
  medians <- vapply(groups, stats::median, 0)
  test_table(test, stats::setNames(medians, paste("median of", names(groups))))
}
