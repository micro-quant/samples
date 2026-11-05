# The library's bricks as functions, for its tests and for R sessions that call them.

#' A brick of the library, as a function
#'
#' The handle() of the brick at a module path, such as "ts.stl", from the package's bricks/
#' folder, or from the folder the option rexamples.bricks names. Its code runs in an environment
#' of its own whose parent is the package's, as the app runs it with the package attached.
#'
#' @param path The brick's module path.
#' @return Its handle() function.
brick <- function(path) {
  folder <- getOption("rexamples.bricks", system.file("bricks", package = "rexamples"))
  file <- file.path(folder, paste0(gsub(".", "/", path, fixed = TRUE), ".R"))
  if (!file.exists(file)) {
    stop(sprintf("rexamples has no brick %s", path), call. = FALSE)
  }
  env <- new.env(parent = environment(brick))
  sys.source(file, envir = env, keep.source = FALSE)
  get("handle", envir = env, inherits = FALSE)
}
