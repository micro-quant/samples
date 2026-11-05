#' A linear mixed-effects model, by nlme's lme
#'
#' Fits a linear model whose intercept, and slopes if picked, vary from group to group around their
#' mean, by nlme::lme, as when each subject is measured several times: the fixed effects, the
#' means, with their standard errors and p-values; the random effects' standard deviations, how
#' much the groups vary; each group's own coefficients; how well it fits; and observed against
#' fitted, with each group's own line, as a Regression Chart's points.
#' @param data data.frame A row per measurement, such as datasets.table's Orthodont, each child's jaw growth from 8 to 14
#' @param response character The column to model, such as distance
#' @param fixed character The fixed effects, as an R formula's right-hand side, such as age + Sex, or age * Sex, or . for every column but the response, the group and the table's index, of columns whose names are R's, of letters, digits, dots and underscores, as nlme reads no other
#' @param random character The effects that vary by group, as an R formula's right-hand side: 1 for an intercept each, or age for an intercept and a slope each
#' @param group character The column of groups, such as Subject
#' @param method character REML, which estimates the variances without bias, or ML, to compare fixed effects by likelihood
#' @return list(fixed_effects = data.frame(character, numeric, numeric, numeric, numeric, numeric), random_effects = data.frame(character, numeric, numeric), groups = data.frame, fit = data.frame(character, numeric), fitted = timeseries(numeric), observed = timeseries(numeric), perfect = timeseries(numeric))
handle <- function(data, response = "distance", fixed = "age + Sex", random = "age", group = "Subject", method = "REML") {
  library(nlme)
  if (!(method %in% c("REML", "ML"))) {
    stop(sprintf("method is %s: it should be REML or ML", method), call. = FALSE)
  }
  if (!(group %in% names(data))) {
    stop(sprintf("data has no column %s to group by: its columns are %s", group, paste(names(data), collapse = ", ")), call. = FALSE)
  }
  formula <- model_formula(data, response, fixed, others = group)
  random <- trimws(random)
  if (random == "") random <- "1"
  grouping <- tryCatch(stats::as.formula(sprintf("~ %s | `%s`", random, group), env = globalenv()), error = function(e) {
    stop(sprintf("the random effects %s aren't a formula's: %s", random, conditionMessage(e)), call. = FALSE)
  })
  missing <- setdiff(all.vars(grouping), names(data))
  if (length(missing) > 0) {
    stop(sprintf("data has no column %s: its columns are %s", paste(missing, collapse = ", "), paste(names(data), collapse = ", ")), call. = FALSE)
  }
  # nlme reads a formula's columns by their names as text, so it can't take a name that isn't R's,
  # such as one with a space: the response and the group go by names of their own while it fits,
  # and terms that name such a column are refused before it tries
  odd <- Filter(function(name) make.names(name) != name, c(all.vars(formula[[3]]), setdiff(all.vars(grouping), group)))
  if (length(odd) > 0) {
    stop(sprintf("nlme's lme can't read the column %s in its terms: it takes only names such as age or Sex, of letters, digits, dots and underscores", paste(odd, collapse = ", ")), call. = FALSE)
  }
  data <- as.data.frame(data)
  fitted_names <- utils::tail(make.unique(c(names(data), "response", "group")), 2)
  data[[fitted_names[[1]]]] <- data[[response]]
  data[[fitted_names[[2]]]] <- factor(as.character(data[[group]]), levels = sort(unique(as.character(data[[group]])), method = "radix"))
  fitted_formula <- stats::as.formula(call("~", as.name(fitted_names[[1]]), formula[[3]]), env = globalenv())
  fitted_grouping <- stats::as.formula(sprintf("~ %s | %s", random, fitted_names[[2]]), env = globalenv())
  model <- tryCatch(
    nlme::lme(fitted_formula, random = fitted_grouping, data = data, method = method, na.action = stats::na.omit),
    error = function(e) stop(sprintf("lme couldn't fit %s with %s: %s", deparse1(formula), deparse1(grouping), conditionMessage(e)), call. = FALSE)
  )
  table <- summary(model)$tTable
  effects <- data.frame(
    term = rownames(table), estimate = table[, "Value"], std_error = table[, "Std.Error"], df = table[, "DF"],
    t_value = table[, "t-value"], p_value = table[, "p-value"]
  )
  rownames(effects) <- NULL
  variances <- nlme::VarCorr(model)
  spread <- data.frame(
    effect = rownames(variances), variance = suppressWarnings(as.numeric(variances[, "Variance"])),
    std_dev = suppressWarnings(as.numeric(variances[, "StdDev"]))
  )
  rownames(spread) <- NULL
  own <- stats::coef(model)
  groups <- cbind(stats::setNames(data.frame(rownames(own)), group), own)
  rownames(groups) <- NULL
  attr(groups, "index") <- group
  fit <- data.frame(
    measure = c("observations", "groups", "log-likelihood", "AIC", "BIC", "residual std dev"),
    value = c(model$dims$N, model$dims$ngrps[[1]], as.numeric(stats::logLik(model)), stats::AIC(model), stats::BIC(model), model$sigma)
  )
  observed <- as.numeric(nlme::getResponse(model))
  fitted <- as.numeric(stats::fitted(model))
  population <- as.numeric(stats::fitted(model, level = 0))
  list(
    fixed_effects = effects, random_effects = spread, groups = groups, fit = fit,
    fitted = points_frame(c(fitted, population), rep(c("by group", "fixed effects only"), each = length(fitted))),
    observed = points_frame(rep(observed, 2), response),
    perfect = points_frame(fitted, "perfect fit")
  )
}
