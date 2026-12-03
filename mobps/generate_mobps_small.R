# MoBPS small smoke-test population generation.
#
# Creates a 400-individual cohort (200 sires + 200 dams) with 2000 SNPs across
# 5 chromosomes, after 3 generations of selection. Writes:
#   mobps/mobps_small_geno.csv  -- n x m dosage matrix (0/1/2)
#   mobps/mobps_small_meta.csv  -- id, sex (1=male, 2=female), tbv
# Run with:
#   Rscript mobps/generate_mobps_small.R

# Optional personal library: set the environment variable OCS_R_LIB to its path.
USER_LIB <- Sys.getenv("OCS_R_LIB", unset = "")
if (nzchar(USER_LIB)) .libPaths(c(USER_LIB, .libPaths()))
suppressMessages(library(MoBPS))

set.seed(42)

# Founders. n.additive = 100 means 100 random QTLs per chromosome.
# Effect distribution defaults to N(0, 1) per QTL; combined trait variance is then
# rescaled to var.target = 1 across the founder population.
cat("creating founders\n")
population <- creating.diploid(
  nindi           = 500,
  nsnp            = 2000,
  chr.nr          = 5,
  n.additive      = 100,         # 100 QTLs per chromosome -> 500 QTLs total
  var.target      = 1,           # target genetic variance
  share.genotyped = 1
)

# 3 breeding generations with truncation selection on true BV.
# Using moderate selection intensity to introduce realistic kinship structure.
heritability <- 0.3
for (g in 1:3) {
  cat("  breeding generation", g, "\n")
  population <- breeding.diploid(
    population,
    breeding.size      = c(200, 200),   # 200 male + 200 female offspring
    selection.size     = c(50,  100),   # parents: 50 sires, 100 dams
    selection.criteria = "bv",
    heritability       = heritability
  )
}

last_gen <- get.ngen(population)
cat("extracting generation", last_gen, "\n")

geno <- get.geno(population, gen = last_gen)   # markers x individuals (m x n)
bv   <- get.bv  (population, gen = last_gen)[1, ]
sex  <- get.sex (population, gen = last_gen)

cat("dim(geno) =", dim(geno), "  length(bv) =", length(bv), "  length(sex) =", length(sex), "\n")

# Transpose to n x m for our pipeline (rows = individuals, cols = SNPs)
geno_t <- t(geno)
n <- nrow(geno_t)
m <- ncol(geno_t)

out_dir <- "mobps"
dir.create(out_dir, showWarnings = FALSE)

geno_csv <- file.path(out_dir, "mobps_small_geno.csv")
meta_csv <- file.path(out_dir, "mobps_small_meta.csv")

write.table(geno_t, geno_csv, sep = ",", row.names = FALSE,
            col.names = FALSE, quote = FALSE)
write.csv(data.frame(id = seq_len(n), sex = sex, tbv = bv),
          meta_csv, row.names = FALSE)

cat("done.  n =", n, "  m =", m, "\n")
cat("wrote", geno_csv, "\n")
cat("wrote", meta_csv, "\n")
