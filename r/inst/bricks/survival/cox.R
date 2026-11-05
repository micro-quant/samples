#' A Cox proportional hazards model, by R's survival
#'
#' Fits a Cox model of the time to an event on the terms picked, by survival::coxph: each term's
#' hazard ratio with its 95% confidence interval and p-value, where a ratio below 1 means fewer
#' events; how well it fits, with the likelihood ratio, Wald and score (log-rank) tests; and the
#' test of its proportional hazards, by survival::cox.zph, where a small p-value means a term's
#' effect changes over time. Ties are handled by Efron's method, R's default, or Breslow's, which
#' Python's statsmodels uses, so the hazard ratio is examples.survival.compare_arms'. It refuses a
#' table with fewer than two events, or no more events than hazard ratios, and a term whose ratio
#' goes to 0 or infinity, as when one arm has every event.
#' @param data data.frame A row per subject, with its time, whether it had the event, and the columns the terms name, such as examples.survival.sample_trial gives
#' @param time character The column of times to the event, or to the last visit for those censored
#' @param event character The column that's 1, TRUE or "1" for the event and 0, FALSE or "0" for censored, where an empty event is censored, as survival.km reads it
#' @param terms character The terms, as an R formula's right-hand side, such as arm, arm + age + sex, or arm + strata(sex), or . for every column but the time, the event and the table's index
#' @param ties character efron or breslow
#' @return list(hazards = data.frame(character, numeric, numeric, numeric, numeric, numeric, numeric), fit = data.frame(character, numeric), proportional = data.frame(character, numeric, numeric, numeric))
handle <- function(data, time = "months", event = "event", terms = "arm", ties = "efron") {
  library(survival)
  rows <- survival_rows(data, time, event)
  survival_cox_events(event, sum(rows$event))
  # The fit reads the times and events as survival.km does: text as numbers, an empty event as censored
  data[[time]] <- as.numeric(data[[time]])
  data[[event]] <- survival_events(data, event)
  if (!(ties %in% c("efron", "breslow"))) {
    stop(sprintf("ties is %s: it should be efron or breslow", ties), call. = FALSE)
  }
  if (trimws(terms) %in% c("", "1")) {
    stop("terms is empty: a Cox model needs a term, such as arm", call. = FALSE)
  }
  formula <- survival_formula(data, time, event, terms)
  data[] <- lapply(data, function(column) if (is.character(column)) factor(column, levels = sort(unique(column), method = "radix")) else column)
  # coxph warns of a coefficient that goes to infinity, such as an arm with every event, by its
  # place among the coefficients
  infinite <- integer()
  model <- tryCatch(
    withCallingHandlers(
      survival::coxph(formula, data = data, ties = ties, model = TRUE),
      warning = function(w) {
        found <- regmatches(conditionMessage(w), regexec("converged before variable +([0-9, ]+)", conditionMessage(w)))[[1]]
        if (length(found) == 2) {
          infinite <<- c(infinite, as.integer(strsplit(found[[2]], "[, ]+")[[1]]))
          invokeRestart("muffleWarning")
        }
      }
    ),
    error = function(e) stop(sprintf("coxph couldn't fit %s: %s", deparse1(formula), conditionMessage(e)), call. = FALSE)
  )
  if (length(stats::coef(model)) == 0) {
    stop(sprintf("the terms %s give no hazard ratio: a Cox model needs a term besides its strata, such as arm + strata(sex)", trimws(terms)), call. = FALSE)
  }
  survival_cox_events(event, model$nevent, length(stats::coef(model)))
  if (length(infinite) > 0) {
    separated <- names(stats::coef(model))[sort(unique(infinite))]
    stop(sprintf(
      "the hazard ratio of %s goes to 0 or infinity, so it has no estimate: the events of %s separate it, such as when one arm has every event",
      paste(separated, collapse = ", "), event
    ), call. = FALSE)
  }
  table <- summary(model)$coefficients
  intervals <- summary(model)$conf.int
  hazards <- data.frame(
    term = rownames(table), hazard_ratio = table[, "exp(coef)"], ci_low = intervals[, "lower .95"],
    ci_high = intervals[, "upper .95"], coefficient = table[, "coef"], std_error = table[, "se(coef)"],
    p_value = table[, "Pr(>|z|)"]
  )
  rownames(hazards) <- NULL
  tests <- summary(model)
  fit <- data.frame(
    measure = c(
      "subjects", "events", "concordance", "likelihood ratio", "likelihood ratio p_value", "Wald", "Wald p_value",
      "score (log-rank)", "score p_value"
    ),
    value = unname(c(
      model$n, model$nevent, tests$concordance[["C"]], tests$logtest[["test"]], tests$logtest[["pvalue"]],
      tests$waldtest[["test"]], tests$waldtest[["pvalue"]], tests$sctest[["test"]], tests$sctest[["pvalue"]]
    ))
  )
  list(hazards = hazards, fit = fit, proportional = survival_proportional(model))
}
