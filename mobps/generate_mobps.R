# Parameterized MoBPS population generator.
#
# Usage:
#   Rscript mobps/generate_mobps.R <config> [seed] [tag]
#
#   seed: RNG seed (default 42, the seed of the original study
#         populations). tag: output name suffix (default <config>);
#         with tag "field_500_s7" outputs go to
#         mobps/mobps_field_500_s7_{geno,meta}.csv for replicate runs.
#
# Available configs:
#   small         -- 200x200 cohort, 3 gens, moderate selection (smoke test)
#   field_500     -- 500x500 cohort, "open" breed: large founders, mild selection
#   nucleus_500   -- 500x500 cohort, "closed nucleus": small founders, intense selection
#   large_1000    -- 1000x1000 cohort, moderate selection
#   smallprog     -- 25x75 cohort, small program: 100 founders, 5 gens, 8 sires and 30 dams per generation
#   smallrel      -- as smallprog with 20 founders and 5 sires and 20 dams per generation (closely related)
#
# Output:
#   mobps/<config>_geno.csv  (n x m dosage 0/1/2, no header)
#   mobps/<config>_meta.csv  (id, sex, tbv columns)
#
# Then run:
#   python mobps/load_mobps_to_npz.py mobps_<config>
#   python scripts/crosspop/run_on_dataset.py data/mobps_<config>.npz

# Optional personal library: set the environment variable OCS_R_LIB to its path.
USER_LIB <- Sys.getenv("OCS_R_LIB", unset = "")
if (nzchar(USER_LIB)) .libPaths(c(USER_LIB, .libPaths()))
suppressMessages(library(MoBPS))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) {
  stop("usage: Rscript mobps/generate_mobps.R <config> [seed] [tag]")
}
CONFIG <- args[1]
SEED <- if (length(args) >= 2) as.integer(args[2]) else 42L
TAG <- if (length(args) >= 3) args[3] else CONFIG
set.seed(SEED)
cat("seed:", SEED, "  output tag:", TAG, "\n")

# Per-config parameter blocks. Sized so each generation's compute fits in
# minutes on commodity hardware.
configs <- list(
  small = list(
    nfounders = 500,  nsnp = 2000,  chr = 5,  qtl = 100,
    n_gens = 3,
    breeding_male = 200, breeding_female = 200,
    sel_male      = 50,  sel_female      = 100
  ),
  field_500 = list(
    # Open breed: large founder pool + mild selection -> low kinship structure
    nfounders = 2000, nsnp = 5000,  chr = 10, qtl = 200,
    n_gens = 3,
    breeding_male = 500, breeding_female = 500,
    sel_male      = 200, sel_female      = 300
  ),
  nucleus_500 = list(
    # Closed nucleus: small founders + intense selection over more gens
    # -> high kinship within last cohort
    nfounders = 300,  nsnp = 5000,  chr = 10, qtl = 200,
    n_gens = 6,
    breeding_male = 500, breeding_female = 500,
    sel_male      = 25,  sel_female      = 50
  ),
  smallprog = list(
    # Small program: 100 founders, five generations of 25 male and 75 female
    # offspring from 8 sires and 30 dams. The last generation (25 + 75
    # animals) is the whole candidate set.
    nfounders = 100,  nsnp = 5000,  chr = 10, qtl = 200,
    n_gens = 5,
    breeding_male = 25, breeding_female = 75,
    sel_male      = 8,  sel_female      = 30
  ),
  smallrel = list(
    # Small, closely related program: as smallprog but 20 founders and 5 sires and
    # 20 dams selected per generation, so the candidates are far more related.
    nfounders = 20,   nsnp = 5000,  chr = 10, qtl = 200,
    n_gens = 5,
    breeding_male = 25, breeding_female = 75,
    sel_male      = 5,  sel_female      = 20
  ),
  large_1000 = list(
    nfounders = 2500, nsnp = 8000,  chr = 10, qtl = 300,
    n_gens = 4,
    breeding_male = 1000, breeding_female = 1000,
    sel_male      = 100,  sel_female      = 200
  )
)

if (!CONFIG %in% names(configs)) {
  stop(paste("unknown config:", CONFIG, "; valid:", paste(names(configs), collapse = ", ")))
}
p <- configs[[CONFIG]]

cat("=== MoBPS config:", CONFIG, "===\n")
cat("  founders:", p$nfounders, "  snps:", p$nsnp, "  chrs:", p$chr,
    "  QTLs:", p$qtl, "\n")
cat("  generations:", p$n_gens,
    "  breeding=(", p$breeding_male, ",", p$breeding_female, ")",
    "  selection=(", p$sel_male, ",", p$sel_female, ")\n")

# Founders with non-zero genetic variance
cat("\ncreating founders...\n")
population <- creating.diploid(
  nindi           = p$nfounders,
  nsnp            = p$nsnp,
  chr.nr          = p$chr,
  n.additive      = p$qtl,    # QTLs PER chromosome
  var.target      = 1,         # rescale to unit genetic variance
  share.genotyped = 1
)

heritability <- 0.3
for (g in seq_len(p$n_gens)) {
  cat("  breeding generation", g, "of", p$n_gens, "\n")
  population <- breeding.diploid(
    population,
    breeding.size      = c(p$breeding_male, p$breeding_female),
    selection.size     = c(p$sel_male, p$sel_female),
    selection.criteria = "bv",
    heritability       = heritability
  )
}

last_gen <- get.ngen(population)
cat("\nextracting generation", last_gen, "\n")

geno <- get.geno(population, gen = last_gen)
bv   <- get.bv(population, gen = last_gen)[1, ]
sex  <- get.sex(population, gen = last_gen)

geno_t <- t(geno)
n <- nrow(geno_t)
m <- ncol(geno_t)
cat("dim(geno_t) =", n, "x", m, "  length(bv) =", length(bv), "\n")
cat("BV stats: mean =", round(mean(bv), 3),
    " sd =", round(sd(bv), 3),
    " min =", round(min(bv), 3),
    " max =", round(max(bv), 3), "\n")
cat("sex: males =", sum(sex == 1), " females =", sum(sex == 2), "\n")

out_dir <- "mobps"
dir.create(out_dir, showWarnings = FALSE)
geno_csv <- file.path(out_dir, paste0("mobps_", TAG, "_geno.csv"))
meta_csv <- file.path(out_dir, paste0("mobps_", TAG, "_meta.csv"))

cat("\nwriting", geno_csv, "...\n")
write.table(geno_t, geno_csv, sep = ",", row.names = FALSE,
            col.names = FALSE, quote = FALSE)
cat("writing", meta_csv, "...\n")
write.csv(data.frame(id = seq_len(n), sex = sex, tbv = bv),
          meta_csv, row.names = FALSE)
cat("done.\n")
