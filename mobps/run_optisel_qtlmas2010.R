# optiSel comparison runner.
#
# Usage:
#   Rscript mobps/run_optisel_qtlmas2010.R <dataset-name>
#
# <dataset-name> matches the .npz stem (e.g. "qtlmas2010", "mobps_small").
# Expects mobps/<dataset>_for_R/{G.csv,meta.csv}.
# Writes results/optisel_<dataset>.csv summary and optisel_<dataset>_oc.csv contributions.
#
# Tries solvers in order alabama -> slsqp -> cccp(loose); each wrapped in
# tryCatch so a memory crash falls through to the next.

# CLI:  Rscript run_optisel.R <dataset> [<max_iters>] [<wall_limit_s>] [<solver_only>]
#   <dataset>       npz stem; default "qtlmas2010"
#   <max_iters>     alabama outer iter cap (also raises slsqp maxeval); default 30
#   <wall_limit_s>  hard elapsed-time cap per solver attempt; default 1800
#   <solver_only>   restrict to a single solver: "alabama" / "slsqp" / "cccp"
#                   (default: try all three in order, falling through on failure)
args <- commandArgs(trailingOnly = TRUE)
DATASET     <- if (length(args) >= 1) args[1] else "qtlmas2010"
MAX_ITERS   <- if (length(args) >= 2) as.integer(args[2]) else 30L
WALL_LIMIT  <- if (length(args) >= 3) as.numeric(args[3]) else 1800
SOLVER_ONLY <- if (length(args) >= 4) args[4] else NA_character_

# Optional personal library: set the environment variable OCS_R_LIB to its path.
USER_LIB <- Sys.getenv("OCS_R_LIB", unset = "")
if (nzchar(USER_LIB)) .libPaths(c(USER_LIB, .libPaths()))
suppressMessages({
  library(optiSel)
  library(data.table)
})

ROOT <- "."
INDIR <- file.path(ROOT, "mobps", paste0(DATASET, "_for_R"))
OUT_CSV <- file.path(ROOT, "results", paste0("optisel_", DATASET, ".csv"))
OUT_OC  <- file.path(ROOT, "results", paste0("optisel_", DATASET, "_oc.csv"))
THETA <- 0.01
RHO <- 1e-4

cat("max iterations:", MAX_ITERS, "  wall-time limit per attempt:",
    WALL_LIMIT, "s\n")

cat("=== optiSel on dataset:", DATASET, "===\n")
cat("  input dir:", INDIR, "\n")

cat("optiSel version:", as.character(packageVersion("optiSel")), "\n")

cat("loading G...\n")
G <- as.matrix(fread(file.path(INDIR, "G.csv"), header = FALSE))
n <- nrow(G)
cat("  G:", n, "x", ncol(G), "\n")

cat("loading meta...\n")
meta <- fread(file.path(INDIR, "meta.csv"))
ids_str <- as.character(meta$id)
rownames(G) <- ids_str
colnames(G) <- ids_str
pop_mean_mu <- mean(meta$mu)
cat("  pop mean mu:", pop_mean_mu, "\n")

# optiSel kinship matrix = G/2 (since G is the "additive relationship" matrix
# and pKin per Wellmann 2019 is the average kinship coefficient).
pKin <- G / 2

# Phenotype/candidate data.frame (optiSel expects character Sex).
phen <- data.frame(
  Indiv       = ids_str,
  Sex         = ifelse(meta$sex == 1, "male", "female"),
  EBV         = meta$mu,
  isCandidate = TRUE,
  Born        = 0L,           # all candidates same generation
  Breed       = DATASET,      # cosmetic; appears in optiSel's diagnostic prints
  stringsAsFactors = FALSE
)

cat("building candes(...)\n")
cand <- candes(phen = phen, pKin = pKin)

cat("constraints: ub.pKin =", THETA, "\n")
con <- list(ub.pKin = THETA)

# Try solvers in order of robustness on large dense problems.
# cccp is precise but memory-hungry (silent OOM at n=3226). alabama uses
# augmented Lagrangian and is first-order, much lighter. slsqp is the
# fallback. We swallow errors and fall through.
solvers_to_try <- list(
  list(name = "alabama",
       opts = list(control.outer = list(itmax = MAX_ITERS, trace = TRUE))),
  list(name = "slsqp",
       opts = list(control = list(maxeval = max(500L, 20L * MAX_ITERS),
                                  xtol_rel = 1e-5))),
  list(name = "cccp",
       opts = list(abstol = 1e-3, reltol = 1e-4,
                   feastol = 1e-3, maxiters = MAX_ITERS))
)

if (!is.na(SOLVER_ONLY)) {
  keep <- vapply(solvers_to_try, function(sv) sv$name == SOLVER_ONLY, logical(1))
  if (!any(keep)) {
    stop("solver_only=", SOLVER_ONLY,
         " not in {alabama, slsqp, cccp}")
  }
  solvers_to_try <- solvers_to_try[keep]
  cat("solver_only set: only attempting", SOLVER_ONLY, "\n")
}

Opt <- NULL
solve_time <- NA
solver_used <- NA
for (sv in solvers_to_try) {
  cat("\n--- attempting solver:", sv$name,
      " (wall-limit ", WALL_LIMIT, "s) ---\n", sep = "")
  t0 <- proc.time()[3]
  res <- tryCatch({
    setTimeLimit(elapsed = WALL_LIMIT, transient = TRUE)
    on.exit(setTimeLimit(elapsed = Inf, transient = FALSE), add = TRUE)
    opticont(method = "max.EBV", cand = cand, con = con,
             solver = sv$name, solver.options = sv$opts, trace = TRUE)
  }, error = function(e) {
    cat("solver", sv$name, "FAILED:", conditionMessage(e), "\n")
    NULL
  })
  setTimeLimit(elapsed = Inf, transient = FALSE)
  if (!is.null(res)) {
    solve_time <- proc.time()[3] - t0
    cat("solver", sv$name, "succeeded in", round(solve_time, 1), "s\n")
    cat("status: ")
    print(res$status)
    Opt <- res
    solver_used <- sv$name
    break
  }
}

if (is.null(Opt)) {
  stop("all solvers failed")
}
cat("\nUsed solver:", solver_used, "\n")
cat("info: ")
str(Opt$info)

oc <- Opt$parent$oc
cat("realized pKin:", round(Opt$mean$pKin, 6), "(target <=", THETA, ")\n")
cat("realized EBV:", round(Opt$mean$EBV, 4), "(differential vs pop mean:",
    round(Opt$mean$EBV - pop_mean_mu, 4), ")\n")
cat("sum(oc):", sum(oc), "  max(oc):", max(oc), "\n")
cat("|oc > rho|:", sum(oc > RHO), "of", length(oc), "\n")

# Realized half-coancestry from the contributions
realized_half_coanc <- 0.5 * as.numeric(t(oc) %*% G %*% oc)
cat("0.5 * c'Gc realized:", round(realized_half_coanc, 6), "\n")

# Sex-aggregated sums
sum_sires <- sum(oc[phen$Sex == "male"])
sum_dams  <- sum(oc[phen$Sex == "female"])
cat("sum(c sires):", round(sum_sires, 6), "  sum(c dams):", round(sum_dams, 6), "\n")

# Selection counts
sel <- oc > RHO
n_sel_sires <- sum(sel & phen$Sex == "male")
n_sel_dams  <- sum(sel & phen$Sex == "female")
cat("selected (oc > rho):", sum(sel), "total =",
    n_sel_sires, "sires +", n_sel_dams, "dams\n")

# Save contributions
write.csv(data.frame(Indiv = phen$Indiv, Sex = phen$Sex, EBV = phen$EBV, oc = oc),
          OUT_OC, row.names = FALSE)
cat("oc saved to", OUT_OC, "\n")

## Helper: coerce possibly-list status into a single string
status_str <- function(s) {
  if (is.null(s)) return(NA_character_)
  if (is.character(s) && length(s) == 1) return(s)
  if (is.list(s)) {
    val <- s$valid
    msg <- s$message
    paste(if (!is.null(val)) paste0("valid=", val),
          if (!is.null(msg)) msg, sep = " ")
  } else {
    paste(as.character(s), collapse = "; ")
  }
}

# Some solvers return obj.fun as a list/structure rather than a numeric.
obj_val <- tryCatch(as.numeric(Opt$obj.fun)[1],
                    error = function(e) NA_real_)
mean_ebv <- tryCatch(as.numeric(Opt$mean$EBV)[1],
                     error = function(e) NA_real_)
mean_pkin <- tryCatch(as.numeric(Opt$mean$pKin)[1],
                      error = function(e) NA_real_)

# Summary row in our standard schema
summary_row <- data.frame(
  formulation       = "optiSel",
  solver            = solver_used,
  theta             = THETA,
  status            = status_str(Opt$status),
  solve_time        = solve_time,
  obj               = obj_val,
  mean_pkin         = mean_pkin,
  mean_ebv          = mean_ebv,
  half_coanc        = realized_half_coanc,
  selection_diff    = mean_ebv - pop_mean_mu,
  sum_c_sires       = sum_sires,
  sum_c_dams        = sum_dams,
  max_c             = max(oc),
  n_selected        = sum(sel),
  n_sel_sires       = n_sel_sires,
  n_sel_dams        = n_sel_dams,
  rho               = RHO
)
write.csv(summary_row, OUT_CSV, row.names = FALSE)
cat("summary saved to", OUT_CSV, "\n")
