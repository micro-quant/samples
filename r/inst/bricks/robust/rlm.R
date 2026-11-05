#' A robust linear model, by MASS's rlm
#'
#' Fits a linear model of a column on others by M-estimation, with MASS::rlm, which gives the rows
#' that fit badly less weight, so a few outliers don't sway it as they sway least squares: its
#' coefficients with their standard errors and t values, beside least squares' (stats::lm); how
#' well it fits; each row with its weight, the least weighted first; and observed against fitted, as a
#' Regression Chart's points, with the rows it gave less than full weight apart.
#' @param data data.frame The rows to fit, such as datasets.table gives
#' @param response character The column to model, such as stack.loss
#' @param terms character The terms, as an R formula's right-hand side, such as Air.Flow + Water.Temp, or . for every column but the response and the table's index, with a column whose name isn't one of R's, such as one with a space, in backticks: `air flow` + Water.Temp
#' @param psi character How fast a row's weight falls as its residual grows: huber, which never reaches 0, or bisquare and hampel, which give the worst outliers none
#' @return list(coefficients = data.frame(character, numeric, numeric, numeric, numeric), fit = data.frame(character, numeric), rows = data.frame, fitted = timeseries(numeric), observed = timeseries(numeric), perfect = timeseries(numeric))
handle <- function(data, response = "stack.loss", terms = "Air.Flow + Water.Temp + Acid.Conc.", psi = "huber") {
  library(MASS)
  functions <- list(huber = MASS::psi.huber, bisquare = MASS::psi.bisquare, hampel = MASS::psi.hampel)
  if (!(psi %in% names(functions))) {
    stop(sprintf("psi is %s: it should be one of %s", psi, paste(names(functions), collapse = ", ")), call. = FALSE)
  }
  formula <- model_formula(data, response, terms)
  model <- tryCatch(
    MASS::rlm(formula, data = data, psi = functions[[psi]], maxit = 50),
    error = function(e) stop(sprintf("rlm couldn't fit %s: %s", deparse1(formula), conditionMessage(e)), call. = FALSE)
  )
  table <- summary(model)$coefficients
  least_squares <- stats::coef(stats::lm(formula, data = data))
  coefficients <- data.frame(
    term = rownames(table), estimate = table[, 1], std_error = table[, 2], t_value = table[, 3],
    least_squares = unname(least_squares[rownames(table)])
  )
  rownames(coefficients) <- NULL
  weights <- model$w
  fit <- data.frame(
    measure = c("observations", "down-weighted", "scale", "iterations", "converged"),
    value = c(length(weights), sum(weights < 1 - 1e-8), model$s, length(model$conv), as.numeric(model$converged))
  )
  frame <- stats::model.frame(formula, data = data)
  observed <- as.numeric(stats::model.response(frame))
  fitted <- as.numeric(stats::fitted(model))
  # The rows of data that the fit kept, those with no missing value in its columns, with their other columns
  kept <- match(rownames(frame), rownames(data))
  rows <- cbind(
    data[kept, setdiff(names(data), response), drop = FALSE],
    data.frame(observed = observed, fitted = fitted, residual = observed - fitted, weight = weights)
  )
  rows <- rows[order(rows$weight, method = "radix"), , drop = FALSE]
  rownames(rows) <- NULL
  index <- attr(data, "index")
  if (length(index) == 1 && index %in% names(rows)) attr(rows, "index") <- index
  # The chart's X: the rows at full weight first, as its line goes with X's first id
  full <- weights >= 1 - 1e-8
  order <- c(which(full), which(!full))
  list(
    coefficients = coefficients, fit = fit, rows = rows,
    fitted = points_frame(fitted[order], ifelse(full[order], "full weight", "down-weighted"), order),
    observed = points_frame(observed[order], response, order),
    perfect = points_frame(fitted[full], "perfect fit", which(full))
  )
}
