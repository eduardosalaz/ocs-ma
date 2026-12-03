# Rounds continuous contributions to whole numbers of offspring with optiSel's own
# function noffspring(), deterministically (random = FALSE) and with its default
# random allocation of the remainder (random = TRUE, one draw per seed).
#
# Usage: Rscript optisel_noffspring.R <in.csv> <out.csv> <N> <n_draws>
#   in.csv   columns theta, Indiv, Sex, oc (contributions; each sex sums to 1/2)
#   out.csv  columns theta, draw, Indiv, nOff (rows with nOff > 0 only);
#            draw 0 is random = FALSE, draws 1..n_draws use set.seed(draw)
#
# Optional personal library: set the environment variable OCS_R_LIB to its path.
USER_LIB <- Sys.getenv("OCS_R_LIB", unset = "")
if (nzchar(USER_LIB)) .libPaths(c(USER_LIB, .libPaths()))
suppressMessages(library(optiSel))

args <- commandArgs(trailingOnly = TRUE)
inp <- read.csv(args[1], stringsAsFactors = FALSE)
N <- as.integer(args[3])
n_draws <- as.integer(args[4])

out <- list()
for (th in unique(inp$theta)) {
  cand <- inp[inp$theta == th, c("Indiv", "Sex", "oc")]
  rownames(cand) <- cand$Indiv
  for (draw in 0:n_draws) {
    if (draw > 0) set.seed(draw)
    r <- noffspring(cand, N, random = draw > 0)
    r <- r[r$nOff > 0, ]
    out[[length(out) + 1]] <- data.frame(theta = th, draw = draw, Indiv = r$Indiv, nOff = r$nOff)
  }
}
write.csv(do.call(rbind, out), args[2], row.names = FALSE)
cat("optiSel", as.character(packageVersion("optiSel")), "rows", sum(sapply(out, nrow)), "\n")
