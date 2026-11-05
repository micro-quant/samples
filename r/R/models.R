# What the model and test bricks share: a model's formula from a table's columns, and a test's
# result as a table of what it measured.

# The families models.glm_fit takes, by the name a viewer picks
FAMILIES <- list(
  gaussian = stats::gaussian, binomial = stats::binomial, poisson = stats::poisson,
  Gamma = stats::Gamma, quasipoisson = stats::quasipoisson
)

#' A model's formula from a response and its terms
#'
#' @param data The data.frame the model is fitted on.
#' @param response The column to model.
#' @param terms The terms, as a formula's right-hand side, such as "wt + hp" or "wool * tension", with
#'   a column whose name isn't one of R's in backticks, such as "`engine size` + hp", or ".", every
#'   column but the response, the table's index and those in others.
#' @param others The columns that "." leaves out besides those, such as a model's groups.
#' @return The formula, once every column it names is in the data, with "." written out. Its response
#'   is the column's name as it is, so it may be any column's, such as "miles per gallon" or "2024-revenue".
model_formula <- function(data, response, terms, others = character()) {
  if (!is.data.frame(data) || nrow(data) == 0) {
    stop("data is empty: it needs a table with a row per observation", call. = FALSE)
  }
  if (!(response %in% names(data))) {
    stop(sprintf("data has no column %s to model: its columns are %s", response, paste(names(data), collapse = ", ")), call. = FALSE)
  }
  terms <- trimws(terms)
  if (terms == "") terms <- "1"
  right <- tryCatch(stats::as.formula(paste("~", terms), env = globalenv()), error = function(e) {
    stop(sprintf("the terms %s aren't a formula's: %s", terms, conditionMessage(e)), call. = FALSE)
  })
  formula <- stats::as.formula(call("~", as.name(response), right[[2]]), env = globalenv())
  missing <- setdiff(all.vars(formula), c(names(data), "."))
  if (length(missing) > 0) {
    stop(sprintf("data has no column %s: its columns are %s", paste(missing, collapse = ", "), paste(names(data), collapse = ", ")), call. = FALSE)
  }
  every_column(formula, data, others)
}

#' A formula with its "." written out
#'
#' @param formula A formula, whose "." stands for every column of data but those its left-hand side names.
#' @param data The data.frame the model is fitted on.
#' @param others The columns that "." leaves out besides those and the table's index, such as a model's groups.
#' @return The formula with "." as the columns it stands for, or as it is when it has no ".".
every_column <- function(formula, data, others = character()) {
  if (!("." %in% all.vars(formula))) {
    return(formula)
  }
  columns <- setdiff(names(data), c(attr(data, "index"), others))
  if (length(setdiff(columns, all.vars(formula[[2]]))) == 0) {
    stop("the terms' . stands for no column: the table has none but the response", call. = FALSE)
  }
  stats::formula(stats::terms(formula, data = data[columns]))
}

#' A family by its name
#'
#' @param family One of gaussian, binomial, poisson, Gamma and quasipoisson.
#' @return The family object.
model_family <- function(family) {
  make <- FAMILIES[[family]]
  if (is.null(make)) {
    stop(sprintf("family is %s: it should be one of %s", family, paste(names(FAMILIES), collapse = ", ")), call. = FALSE)
  }
  make()
}

#' A two-sample test's result as a table
#'
#' @param test What t.test or wilcox.test gives.
#' @param extra More rows, as a named numeric vector, such as each group's mean.
#' @return A data.frame of measure and value.
test_table <- function(test, extra = numeric()) {
  values <- c(statistic = unname(test$statistic), extra)
  if (!is.null(test$parameter)) values <- c(values, df = unname(test$parameter))
  values <- c(values, p_value = test$p.value)
  if (!is.null(test$conf.int)) {
    values <- c(values, ci_low = test$conf.int[[1]], ci_high = test$conf.int[[2]])
  }
  if (!is.null(test$estimate)) {
    estimates <- test$estimate
    names(estimates) <- if (is.null(names(estimates))) "estimate" else names(estimates)
    values <- c(values, estimates)
  }
  data.frame(measure = names(values), value = unname(values))
}

#' The values of a table's two groups
#'
#' @param data A data.frame.
#' @param value The column of numbers, which may be text of numbers, as Python's tables can give them.
#' @param group The column with two groups.
#' @return The two groups' values, without the missing ones, as a list named by the groups, once value is
#'   a column of numbers and each group has at least two of them.
two_groups <- function(data, value, group) {
  for (column in c(value, group)) {
    if (!(column %in% names(data))) {
      stop(sprintf("data has no column %s: its columns are %s", column, paste(names(data), collapse = ", ")), call. = FALSE)
    }
  }
  column <- data[[value]]
  if (is.factor(column)) column <- as.character(column)
  if (is.character(column)) column <- trimws(column)
  numbers <- suppressWarnings(as.numeric(column))
  text <- !is.na(column) & !(column %in% "") & is.na(numbers)
  if (!(is.numeric(column) || is.logical(column) || is.character(column)) || any(text)) {
    example <- if (any(text)) sprintf(", such as %s", column[text][[1]]) else ""
    stop(sprintf("%s isn't a column of numbers%s: the test compares numbers, such as mpg", value, example), call. = FALSE)
  }
  groups <- split(numbers, as.character(data[[group]]))
  if (length(groups) != 2) {
    stop(sprintf("%s has %d groups: the test compares two", group, length(groups)), call. = FALSE)
  }
  groups <- lapply(groups, function(values) values[!is.na(values)])
  for (name in names(groups)) {
    count <- length(groups[[name]])
    if (count < 2) {
      stop(sprintf("the group %s of %s has %d %s of %s: the test needs two or more in each group", name, group, count, if (count == 1) "value" else "values", value), call. = FALSE)
    }
  }
  groups
}

#' A test's confidence, as a share
#'
#' @param confidence The confidence level of a test's interval, in %, as a viewer gives it.
#' @return The level as a share, such as 0.95, once it's from 50 to under 100, as Python's abtest takes it.
test_confidence <- function(confidence) {
  level <- if (length(confidence) == 1 && (is.numeric(confidence) || is.character(confidence))) suppressWarnings(as.numeric(confidence)) else NA
  if (is.na(level) || level < 50 || level >= 100) {
    shown <- if (length(confidence) != 1 || is.na(confidence) || identical(trimws(as.character(confidence)), "")) "empty" else as.character(confidence)
    stop(sprintf("confidence is %s: give a %% from 50 to under 100, such as 95", shown), call. = FALSE)
  }
  level / 100
}

#' Whether every group's values are the same
#'
#' @param groups The groups' values, as two_groups() gives them.
#' @return TRUE when no group's values vary.
constant_groups <- function(groups) {
  all(vapply(groups, function(values) length(unique(values)) == 1, TRUE))
}
