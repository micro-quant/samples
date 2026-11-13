#' One of R's data sets as a table
#'
#' A table from R's datasets package, or nlme's: mtcars, 32 cars that Motor Trend tested in 1974,
#' with their miles per gallon (mpg), weight in thousands of pounds (wt), horsepower (hp),
#' transmission (am, 1 for manual), engine shape (vs, 1 for straight) and more, by car; warpbreaks,
#' the breaks in yarn by wool and tension; ToothGrowth, guinea pigs' tooth length by supplement and
#' dose; sleep, the extra hours of sleep two drugs gave ten patients; stackloss, a plant's loss of
#' ammonia on 21 days, by its air flow, water temperature and acid concentration; or Orthodont, from
#' nlme, the distance from the pituitary to the pterygomaxillary fissure, in mm, of 27 children at
#' ages 8, 10, 12 and 14, by Subject and Sex. Factors come as text.
#' @param name character The data set, mtcars when left empty
#' @return data.frame
handle <- function(name = "mtcars") {
  sets <- c("mtcars", "warpbreaks", "ToothGrowth", "sleep", "stackloss", "Orthodont")
  if (name == "") name <- "mtcars"
  if (!(name %in% sets)) {
    stop(sprintf("name is %s: it should be one of %s", name, paste(sets, collapse = ", ")), call. = FALSE)
  }
  data <- if (name == "Orthodont") data.frame(as.list(nlme::Orthodont)) else get(name, envir = asNamespace("datasets"))
  data[] <- lapply(data, function(column) if (is.factor(column)) as.character(column) else column)
  if (name == "mtcars") {
    data <- cbind(car = rownames(data), data)
    rownames(data) <- NULL
    attr(data, "index") <- "car"
  }
  data
}
