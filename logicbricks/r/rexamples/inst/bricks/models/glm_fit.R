#' A generalised linear model, by R's glm
#'
#' Fits a generalised linear model of a column on others, by stats::glm: its coefficients with
#' their standard errors, z or t values and p-values, how well it fits, and each row's observed
#' value against the model's prediction, as a table and as a Regression Chart's points. Rows a
#' viewer selected in a table are left out of the fit, to see how much they sway it, but are still
#' predicted.
#' @param data data.frame The rows to fit, such as datasets.table gives
#' @param response character The column to model, such as am, which is 0 or 1, for binomial
#' @param terms character The terms, as an R formula's right-hand side, such as wt + hp, or wool * tension, or . for every column but the response and the table's index, with a column whose name isn't one of R's, such as one with a space, in backticks: `engine size` + hp
#' @param family character gaussian, binomial (for 0 or 1), poisson (for counts), Gamma or quasipoisson, each with its canonical link
#' @param exclude data.frame The rows a table's Selected Values gives, which the fit leaves out: those whose index or columns match
#' @return list(coefficients = data.frame(character, numeric, numeric, numeric, numeric), fit = data.frame(character, numeric), rows = data.frame, predicted = timeseries(numeric), observed = timeseries(numeric), perfect = timeseries(numeric))
handle <- function(data, response = "am", terms = "wt + hp", family = "binomial", exclude = NULL) {
  formula <- model_formula(data, response, terms)
  left_out <- excluded_rows(data, exclude)
  kept <- data[!left_out, , drop = FALSE]
  model <- tryCatch(
    stats::glm(formula, family = model_family(family), data = kept),
    error = function(e) stop(sprintf("glm couldn't fit %s: %s", deparse1(formula), conditionMessage(e)), call. = FALSE)
  )
  table <- summary(model)$coefficients
  coefficients <- data.frame(
    term = rownames(table), estimate = table[, 1], std_error = table[, 2],
    statistic = table[, 3], p_value = table[, 4]
  )
  rownames(coefficients) <- NULL
  fit <- data.frame(
    measure = c("observations", "left out", "deviance", "null deviance", "AIC", "dispersion"),
    value = c(stats::nobs(model), sum(left_out), stats::deviance(model), model$null.deviance, stats::AIC(model), summary(model)$dispersion)
  )
  observed <- as.numeric(data[[response]])
  prediction <- as.numeric(stats::predict(model, newdata = data, type = "response"))
  rows <- data.frame(observed = observed, predicted = prediction, left_out = left_out)
  index <- attr(data, "index")
  if (length(index) == 1 && index %in% names(data)) {
    rows <- cbind(stats::setNames(data[index], index), rows)
    attr(rows, "index") <- index
  }
  # The chart's X: the rows fitted first, as its line goes with X's first id, then those left out
  order <- c(which(!left_out), which(left_out))
  kept <- which(!left_out)
  list(
    coefficients = coefficients, fit = fit, rows = rows,
    predicted = points_frame(prediction[order], ifelse(left_out[order], "left out", "predicted"), order),
    observed = points_frame(observed[order], response, order),
    perfect = points_frame(prediction[kept], "perfect prediction", kept)
  )
}

# Which of data's rows a selection names: by its index, or else by the columns it shares with data
excluded_rows <- function(data, exclude) {
  if (is.null(exclude) || !is.data.frame(exclude) || nrow(exclude) == 0) {
    return(rep(FALSE, nrow(data)))
  }
  index <- intersect(attr(data, "index"), names(exclude))
  by <- if (length(index) > 0) index else intersect(names(data), names(exclude))
  if (length(by) == 0) {
    return(rep(FALSE, nrow(data)))
  }
  key <- function(frame) do.call(paste, c(lapply(by, function(name) as.character(frame[[name]])), sep = "\r"))
  key(data) %in% key(exclude)
}
