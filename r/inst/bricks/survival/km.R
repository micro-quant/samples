#' Kaplan-Meier curves by group, by R's survival
#'
#' Estimates the share of each group still free of the event over time, by survival::survfit, for a
#' Regression Chart (X: x, Y: y), as examples.survival.kaplan_meier does in Python. Subjects who are
#' censored count until their last visit, then leave the count. It also gives each group's subjects,
#' events and median time to the event, with its 95% confidence interval, and the share free of the
#' event at a time, and the log-rank test of whether the groups differ, by survival::survdiff.
#' @param data data.frame A row per subject, with its time, whether it had the event, and its group, such as examples.survival.sample_trial gives
#' @param time character The column of times to the event, or to the last visit for those censored
#' @param event character The column that's 1, TRUE or "1" for the event and 0, FALSE or "0" for censored, where an empty event is censored, as survival.cox reads it
#' @param group character The column of groups, a curve each, or empty for one curve of all
#' @param at numeric When to read each group's share free of the event, in the times' unit
#' @return list(x = timeseries(numeric), y = timeseries(numeric), groups = data.frame(character, numeric, numeric, numeric, numeric, numeric, numeric), logrank = data.frame(character, numeric))
handle <- function(data, time = "months", event = "event", group = "arm", at = 24) {
  library(survival)
  rows <- survival_rows(data, time, event, group)
  if (is.na(at) || at < 0) {
    stop(sprintf("at is %s: it should be a time of 0 or more", format(at)), call. = FALSE)
  }
  labels <- sort(unique(rows$group), method = "radix")
  times <- numeric()
  shares <- numeric()
  ids <- character()
  groups <- lapply(labels, function(name) {
    fit <- survival::survfit(survival::Surv(time, event) ~ 1, data = rows[rows$group == name, , drop = FALSE])
    events <- fit$n.event > 0
    times <<- c(times, 0, fit$time[events])
    shares <<- c(shares, 100, 100 * fit$surv[events])
    ids <<- c(ids, rep(name, sum(events) + 1))
    median <- unname(summary(fit)$table[c("median", "0.95LCL", "0.95UCL")])
    data.frame(
      group = name, subjects = as.numeric(fit$n), events = sum(fit$n.event), median = median[[1]],
      median_low = median[[2]], median_high = median[[3]], event_free = 100 * free_at(fit, at)
    )
  })
  logrank <- if (length(labels) < 2) {
    data.frame(measure = character(), value = numeric())
  } else {
    test <- survival::survdiff(survival::Surv(time, event) ~ group, data = rows)
    df <- length(labels) - 1
    data.frame(measure = c("chi-squared", "df", "p_value"), value = c(test$chisq, df, stats::pchisq(test$chisq, df, lower.tail = FALSE)))
  }
  list(
    x = points_frame(round(times, 2), ids),
    y = points_frame(round(shares, 2), "Event-free (%)"),
    groups = do.call(rbind, groups),
    logrank = logrank
  )
}

# The share of a Kaplan-Meier fit free of the event at a time: 1 before the first event, and the last
# estimate once past the last time, which a censored subject may end
free_at <- function(fit, at) {
  before <- fit$time <= at
  if (!any(before)) 1 else fit$surv[[max(which(before))]]
}
