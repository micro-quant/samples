#' One of R's monthly data sets
#'
#' A monthly series from R's datasets package, a row a month, each month at its first day:
#' AirPassengers, the international airline passengers, in thousands, from 1949 to 1960 (Box and
#' Jenkins); co2, the CO2 at Mauna Loa, in ppm, from 1959 to 1997; nottem, Nottingham's average air
#' temperature, in °F, from 1920 to 1939; ldeaths, the deaths from lung diseases in the UK, from
#' 1974 to 1979; UKDriverDeaths, the car drivers killed or seriously injured in Great Britain, from
#' 1969 to 1984; or USAccDeaths, the accidental deaths in the US, from 1973 to 1978.
#' @param name character The data set, AirPassengers when left empty
#' @return data.frame(POSIXct, numeric)
handle <- function(name = "AirPassengers") {
  sets <- c("AirPassengers", "co2", "nottem", "ldeaths", "UKDriverDeaths", "USAccDeaths")
  if (name == "") name <- "AirPassengers"
  if (!(name %in% sets)) {
    stop(sprintf("name is %s: it should be one of %s", name, paste(sets, collapse = ", ")), call. = FALSE)
  }
  x <- get(name, envir = asNamespace("datasets"))
  data.frame(month = month_starts(x), value = as.numeric(x))
}
