# Installs into the library named by the environment variable OCS_R_LIB when it is set,
# otherwise into the first library on the default search path.
USER_LIB <- Sys.getenv("OCS_R_LIB", unset = "")
if (nzchar(USER_LIB)) .libPaths(c(USER_LIB, .libPaths())) else USER_LIB <- .libPaths()[1]
install.packages("optiSel", lib = USER_LIB, repos = "https://cloud.r-project.org")
cat("\nInstalled to:", USER_LIB, "\n")
cat("optiSel version:", as.character(packageVersion("optiSel")), "\n")
