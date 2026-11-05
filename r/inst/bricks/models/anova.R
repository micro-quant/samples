#' The analysis of deviance of a generalised linear model
#'
#' Fits the model that models.glm_fit does, and tests each term as it's added in turn, by R's anova:
#' the deviance it explains, with a chi-squared test, or an F test for the gaussian family.
#' @param data data.frame The rows to fit, such as datasets.table gives
#' @param response character The column to model
#' @param terms character The terms, as an R formula's right-hand side, such as wt + hp, or . for every column but the response and the table's index, with a column whose name isn't one of R's, such as one with a space, in backticks: `engine size` + hp
#' @param family character gaussian, binomial, poisson, Gamma or quasipoisson
#' @return data.frame(character, numeric, numeric, numeric, numeric, numeric)
handle <- function(data, response = "am", terms = "wt + hp", family = "binomial") {
  formula <- model_formula(data, response, terms)
  model <- tryCatch(
    stats::glm(formula, family = model_family(family), data = data),
    error = function(e) stop(sprintf("glm couldn't fit %s: %s", deparse1(formula), conditionMessage(e)), call. = FALSE)
  )
  test <- if (family %in% c("gaussian", "Gamma", "quasipoisson")) "F" else "Chisq"
  table <- stats::anova(model, test = test)
  p <- table[[ncol(table)]]
  data.frame(
    term = rownames(table), df = table$Df, deviance = table$Deviance,
    residual_df = table$`Resid. Df`, residual_deviance = table$`Resid. Dev`, p_value = p
  )
}
