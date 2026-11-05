# The Veterans' Administration lung cancer trial, which survival ships, with its arms as text
veteran <- function() {
  data <- survival::veteran
  data$trt <- ifelse(data$trt == 1, "standard", "test")
  data$celltype <- as.character(data$celltype)
  data
}

test_that("survival.km gives each arm's Kaplan-Meier curve, its median and the log-rank test", {
  km <- brick("survival.km")(veteran(), time = "time", event = "status", group = "trt", at = 100)
  reference <- survival::survfit(survival::Surv(time, status) ~ trt, data = veteran())
  expect_equal(km$groups$group, c("standard", "test"))
  expect_equal(km$groups$subjects, c(69, 68))
  expect_equal(km$groups$events, c(64, 64))
  expect_equal(km$groups$median, unname(summary(reference)$table[, "median"]))
  expect_equal(km$groups$median_low, unname(summary(reference)$table[, "0.95LCL"]))
  expect_equal(km$groups$event_free, 100 * summary(reference, times = 100)$surv, tolerance = 1e-8)
  logrank <- survival::survdiff(survival::Surv(time, status) ~ trt, data = veteran())
  expect_equal(km$logrank$measure, c("chi-squared", "df", "p_value"))
  expect_equal(km$logrank$value[[1]], logrank$chisq, tolerance = 1e-8)
  expect_gt(km$logrank$value[[3]], 0.5)
  expect_equal(attr(km$x, "index"), c("timestamp", "id"))
  expect_equal(unique(km$x$id), c("standard", "test"))
  expect_equal(unique(km$y$id), "Event-free (%)")
  expect_equal(km$x$timestamp, km$y$timestamp)
  standard <- km$x$id == "standard"
  expect_equal(km$x$value[standard][1:2], c(0, 3))
  expect_equal(km$y$value[standard][[1]], 100)
  expect_equal(km$y$value[standard][[2]], round(100 * 68 / 69, 2))
})

test_that("survival.km draws one curve without a group, and refuses a table it can't read", {
  km <- brick("survival.km")(veteran(), time = "time", event = "status", group = "")
  expect_equal(km$groups$group, "All")
  expect_equal(km$groups$subjects, 137)
  expect_equal(nrow(km$logrank), 0)
  expect_error(brick("survival.km")(veteran()), "no column months, event, arm")
  bad <- veteran()
  bad$status[[1]] <- 2
  expect_error(brick("survival.km")(bad, time = "time", event = "status", group = "trt"), "1 for the event")
  expect_error(brick("survival.km")(veteran(), time = "time", event = "status", group = "trt", at = -1), "time of 0 or more")
})

test_that("survival.cox gives the hazard ratios, the fit's tests and the test of proportional hazards", {
  cox <- brick("survival.cox")(veteran(), time = "time", event = "status", terms = "trt + karno + age")
  reference <- survival::coxph(survival::Surv(time, status) ~ trt + karno + age, data = veteran())
  expect_equal(cox$hazards$term, c("trttest", "karno", "age"))
  expect_equal(cox$hazards$hazard_ratio, unname(exp(stats::coef(reference))), tolerance = 1e-8)
  expect_equal(cox$hazards$ci_low, unname(summary(reference)$conf.int[, "lower .95"]), tolerance = 1e-8)
  expect_equal(cox$hazards$p_value, unname(summary(reference)$coefficients[, "Pr(>|z|)"]), tolerance = 1e-8)
  expect_equal(cox$fit$value[cox$fit$measure == "subjects"], 137)
  expect_equal(cox$fit$value[cox$fit$measure == "events"], 128)
  expect_equal(cox$fit$value[cox$fit$measure == "concordance"], unname(reference$concordance[["concordance"]]), tolerance = 1e-8)
  expect_equal(cox$fit$value[cox$fit$measure == "likelihood ratio p_value"], summary(reference)$logtest[["pvalue"]], tolerance = 1e-8)
  expect_equal(cox$proportional$term, c("trt", "karno", "age", "GLOBAL"))
  expect_equal(cox$proportional$p_value, unname(survival::cox.zph(reference)$table[, "p"]), tolerance = 1e-8)
  # The Karnofsky score's effect fades over time, as the trial's analyses found
  expect_lt(cox$proportional$p_value[[2]], 0.01)
})

test_that("survival.cox takes Breslow's ties and strata, and refuses a model with no term", {
  breslow <- brick("survival.cox")(veteran(), time = "time", event = "status", terms = "trt", ties = "breslow")
  reference <- survival::coxph(survival::Surv(time, status) ~ trt, data = veteran(), ties = "breslow")
  expect_equal(breslow$hazards$coefficient, unname(stats::coef(reference)), tolerance = 1e-8)
  efron <- brick("survival.cox")(veteran(), time = "time", event = "status", terms = "trt")
  expect_false(isTRUE(all.equal(efron$hazards$coefficient, breslow$hazards$coefficient, tolerance = 1e-8)))
  strata <- brick("survival.cox")(veteran(), time = "time", event = "status", terms = "trt + strata(celltype)")
  expect_equal(strata$hazards$term, "trttest")
  expect_error(brick("survival.cox")(veteran(), time = "time", event = "status", terms = ""), "needs a term")
  expect_error(brick("survival.cox")(veteran(), time = "time", event = "status", ties = "exact"), "efron or breslow")
  expect_error(brick("survival.cox")(veteran(), time = "time", event = "status", terms = "trt + stage"), "no column stage")
})

test_that("survival.cox takes . for every column but the time and the event", {
  cox <- brick("survival.cox")(veteran(), time = "time", event = "status", terms = ".")
  reference <- survival::coxph(survival::Surv(time, status) ~ ., data = veteran())
  expect_equal(cox$hazards$term, names(stats::coef(reference)))
  expect_equal(cox$hazards$hazard_ratio, unname(exp(stats::coef(reference))), tolerance = 1e-8)
  expect_false(any(c("time", "status") %in% cox$proportional$term))
  strata <- brick("survival.cox")(veteran(), time = "time", event = "status", terms = ". - celltype + strata(celltype)")
  expect_false(any(grepl("celltype", strata$hazards$term)))
  expect_equal(nrow(strata$hazards), 5)
})

# A small trial whose events are as Python's tables give them
trial <- function(event = c(1, 0, 1, 1, 0, 1, 1, 0, 1, 0)) {
  data.frame(months = c(5, 8, 12, 3, 20, 25, 7, 9, 14, 30), event = event, arm = rep(c("A", "B"), each = 5))
}

test_that("survival.cox reads the events as survival.km does: 1 and 0, TRUE and FALSE, or text, with an empty one censored", {
  numbers <- brick("survival.cox")(trial())
  reference <- survival::coxph(survival::Surv(months, event) ~ arm, data = trial())
  expect_equal(numbers$hazards$hazard_ratio, unname(exp(stats::coef(reference))), tolerance = 1e-8)
  for (event in list(c(TRUE, FALSE, TRUE, TRUE, FALSE, TRUE, TRUE, FALSE, TRUE, FALSE), c("1", "0", "1", "1", "0", "1", "1", "0", "1", "0"))) {
    cox <- brick("survival.cox")(trial(event))
    expect_equal(cox$hazards$hazard_ratio, numbers$hazards$hazard_ratio, tolerance = 1e-8)
    expect_equal(cox$fit$value, numbers$fit$value, tolerance = 1e-8)
    expect_equal(brick("survival.km")(trial(event), group = "arm")$groups, brick("survival.km")(trial(), group = "arm")$groups)
  }
  empty <- trial(c(1, NA, 1, 1, 0, 1, 1, 0, 1, 0))
  text <- trial(c("1", "", "1", "1", "0", "1", "1", "0", "1", "0"))
  cox <- brick("survival.cox")(empty)
  expect_equal(cox$hazards$hazard_ratio, brick("survival.cox")(text)$hazards$hazard_ratio, tolerance = 1e-8)
  expect_equal(cox$hazards$hazard_ratio, numbers$hazards$hazard_ratio, tolerance = 1e-8)
  km <- brick("survival.km")(empty, group = "arm")
  expect_equal(cox$fit$value[cox$fit$measure == "subjects"], sum(km$groups$subjects))
  expect_equal(cox$fit$value[cox$fit$measure == "events"], sum(km$groups$events))
  expect_error(brick("survival.cox")(trial(c("1", "0", "yes", "1", "0", "1", "1", "0", "1", "0"))), "1 for the event")
  expect_error(brick("survival.km")(trial(c("1", "0", "yes", "1", "0", "1", "1", "0", "1", "0"))), "1 for the event")
})

test_that("survival.cox says a model of strata alone has no hazard ratio", {
  expect_error(brick("survival.cox")(veteran(), time = "time", event = "status", terms = "strata(celltype)"), "needs a term besides its strata")
})

# The veterans' trial with only some of its events, the others censored
events <- function(keep) {
  data <- veteran()
  data$status[!(seq_len(nrow(data)) %in% keep)] <- 0
  data
}

test_that("survival.cox refuses a table with too few events for its terms, naming the event column and the count", {
  expect_error(brick("survival.cox")(events(integer()), time = "time", event = "status", terms = "trt"), "^status has 0 events: a Cox model needs events in at least two subjects$")
  expect_error(brick("survival.cox")(events(1), time = "time", event = "status", terms = "trt"), "^status has 1 event: a Cox model needs events in at least two subjects$")
  standard <- which(veteran()$trt == "standard")[[1]]
  test <- which(veteran()$trt == "test")[[1]]
  expect_error(
    brick("survival.cox")(events(c(standard, test)), time = "time", event = "status", terms = "trt + karno + age"),
    "^status has 2 events: a Cox model of 3 hazard ratios needs more events than ratios"
  )
  # An event whose subject has no value for a term isn't the model's
  missing <- events(c(standard, test, test + 1))
  missing$karno[c(standard, test)] <- NA
  expect_error(brick("survival.cox")(missing, time = "time", event = "status", terms = "trt + karno"), "^status has 1 event: a Cox model needs")
})

test_that("survival.cox says which term's hazard ratio has no estimate when one arm has every event", {
  one_arm <- events(which(veteran()$trt == "test"))
  expect_error(
    brick("survival.cox")(one_arm, time = "time", event = "status", terms = "trt"),
    "^the hazard ratio of trttest goes to 0 or infinity, so it has no estimate: the events of status separate it"
  )
  expect_error(brick("survival.cox")(one_arm, time = "time", event = "status", terms = "karno + trt"), "the hazard ratio of trttest goes to 0")
  # The same arms with an event in each fit
  cox <- brick("survival.cox")(events(c(which(veteran()$trt == "test"), 1)), time = "time", event = "status", terms = "trt")
  expect_gt(cox$hazards$hazard_ratio, 1)
})

test_that("survival.cox keeps its hazard ratios when the test of proportional hazards fails", {
  model <- survival::coxph(survival::Surv(time, status) ~ trt, data = veteran())
  expect_equal(survival_proportional(model)$p_value, unname(survival::cox.zph(model)$table[, "p"]), tolerance = 1e-8)
  # A model cox.zph can't test, as when its events are too few, gives no rows rather than an error
  untestable <- suppressWarnings(survival_proportional(structure(list(), class = "coxph")))
  expect_equal(nrow(untestable), 0)
  expect_equal(names(untestable), c("term", "chi_squared", "df", "p_value"))
})
