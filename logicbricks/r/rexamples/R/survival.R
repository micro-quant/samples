# What the survival bricks share: a table of subjects as the times, events and groups that
# survival's functions take, and a model's terms with its survival response.

#' The subjects of a table, as survival's functions take them
#'
#' @param data A data.frame, a row a subject.
#' @param time The column of times to the event, or to the last visit for those censored.
#' @param event The column that's 1, TRUE or "1" for the event, and 0, FALSE or "0" for censored, as
#'   survival_events() reads it, where an empty event is censored.
#' @param group The column of groups, or "" for one group of all, called "All".
#' @return A data.frame of time, event (0 or 1) and group, as text, without the rows that have no time.
survival_rows <- function(data, time, event, group = "") {
  if (!is.data.frame(data) || nrow(data) == 0) {
    stop("data is empty: it needs a table with a row per subject", call. = FALSE)
  }
  columns <- c(time, event, if (group != "") group)
  missing <- setdiff(columns, names(data))
  if (length(missing) > 0) {
    stop(sprintf("data has no column %s: its columns are %s", paste(missing, collapse = ", "), paste(names(data), collapse = ", ")), call. = FALSE)
  }
  rows <- data.frame(
    time = as.numeric(data[[time]]),
    event = survival_events(data, event),
    group = if (group == "") "All" else as.character(data[[group]])
  )
  rows <- rows[!is.na(rows$time), , drop = FALSE]
  if (nrow(rows) == 0) {
    stop(sprintf("%s has no times", time), call. = FALSE)
  }
  if (any(rows$time < 0)) {
    stop(sprintf("%s has times below 0", time), call. = FALSE)
  }
  rows
}

#' A table's events, as 0 and 1
#'
#' @param data A data.frame, a row a subject.
#' @param event The column that's 1, TRUE or "1" for the event, and 0, FALSE or "0" for censored, as
#'   Python's numbers, booleans and text cross to R.
#' @return The events as numbers, 1 for the event and 0 for censored, where an empty event, NA or "",
#'   is censored, as the subject is known to have had no event until its time.
survival_events <- function(data, event) {
  column <- data[[event]]
  if (is.factor(column)) column <- as.character(column)
  if (is.character(column)) column <- trimws(column)
  events <- suppressWarnings(as.numeric(column))
  empty <- is.na(column) | (is.character(column) & column %in% "")
  if (any(!empty & (is.na(events) | !(events %in% c(0, 1))))) {
    stop(sprintf("%s should be 1 for the event and 0 for censored", event), call. = FALSE)
  }
  ifelse(empty, 0, events)
}

#' A survival model's formula from a table's columns
#'
#' @param data The data.frame the model is fitted on.
#' @param time The column of times.
#' @param event The column of events.
#' @param terms The terms, as a formula's right-hand side, such as "arm + age" or "arm + strata(sex)",
#'   or ".", every column but the time, the event and the table's index.
#' @return The formula, Surv(time, event) ~ terms, once every column it names is in the data, with "."
#'   written out.
survival_formula <- function(data, time, event, terms) {
  terms <- trimws(terms)
  if (terms == "") terms <- "1"
  response <- sprintf("survival::Surv(`%s`, `%s`)", time, event)
  formula <- tryCatch(stats::as.formula(paste(response, "~", terms), env = globalenv()), error = function(e) {
    stop(sprintf("the terms %s aren't a formula's: %s", terms, conditionMessage(e)), call. = FALSE)
  })
  missing <- setdiff(all.vars(formula), c(names(data), "."))
  if (length(missing) > 0) {
    stop(sprintf("data has no column %s: its columns are %s", paste(missing, collapse = ", "), paste(names(data), collapse = ", ")), call. = FALSE)
  }
  every_column(formula, data)
}

#' Stops unless a Cox model has the events to fit
#'
#' @param event The column of events, to name it.
#' @param events How many events the table has.
#' @param ratios How many hazard ratios the model fits.
survival_cox_events <- function(event, events, ratios = 1) {
  noun <- if (events == 1) "event" else "events"
  if (events < 2) {
    stop(sprintf("%s has %d %s: a Cox model needs events in at least two subjects", event, events, noun), call. = FALSE)
  }
  if (events <= ratios) {
    stop(sprintf("%s has %d %s: a Cox model of %d hazard ratios needs more events than ratios, so fewer terms", event, events, noun, ratios), call. = FALSE)
  }
}

#' A Cox model's test of proportional hazards, by survival::cox.zph
#'
#' @param model What survival::coxph gives.
#' @return A data.frame of term, chi_squared, df and p_value, a row a term and one for the whole model,
#'   which is empty, with a warning that says why, when cox.zph can't test the model, so that its hazard
#'   ratios still stand.
survival_proportional <- function(model) {
  zph <- tryCatch(survival::cox.zph(model)$table, error = function(e) {
    warning(sprintf("cox.zph couldn't test the proportional hazards: %s", conditionMessage(e)), call. = FALSE)
    matrix(numeric(), 0, 3, dimnames = list(character(), c("chisq", "df", "p")))
  })
  proportional <- data.frame(term = as.character(rownames(zph)), chi_squared = zph[, "chisq"], df = zph[, "df"], p_value = zph[, "p"])
  rownames(proportional) <- NULL
  proportional
}
