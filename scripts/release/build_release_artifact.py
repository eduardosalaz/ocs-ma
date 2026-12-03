"""Assemble the Zenodo / GitHub release archive for the manuscript
"How much genetic gain is lost by rounding optimum contributions to whole matings?
A one-generation upper bound for breeding programs of different size".

What goes in (everything the paper's evidence chain needs):
  - code: scripts/*/*.py, models/*.mod, julia/*.jl (+ gocsma_env toml), mobps/*.py, mobps/*.R
  - metadata: README.md, LICENSE, CITATION.cff, .zenodo.json, environment.txt
  - data: data/*.npz (QTLMAS2010, all MoBPS cohorts incl. replicate seeds, the PIC candidate cohort),
          data/QTLMAS2010gen.txt, GOCSMA/tbv.txt (inputs of load_qtlmas2010.py),
          mobps/<cohort>_geno.csv + *_meta.csv when present (MoBPS raw exports)
  - results: results/*.csv, results/*.npz, results/<cohort>/*, results/figures/*,
             results/logs/*.log (every per-solve solver log)
  - manuscript: ocs_ma_paper/*.tex, references.bib, figures/, compiled main.pdf and
                additional_file_1.pdf
What stays out: .venv, robust_ma (second paper), cloned third-party repos
(GOCSMA/, MoBPS/ apart from tbv.txt), the gocsma_env Julia environment, the
MoBPS package tarballs under mobps/, LaTeX build intermediates, PDFs of
other papers.

Usage: python scripts/release/build_release_artifact.py [--out release/ocs-ma-v1.0.0] [--zip]
Prints a manifest with sizes and writes MANIFEST.txt (sha256 per file).
"""
from pathlib import Path
import argparse
import hashlib
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]

CODE_GLOBS = ["scripts/*/*.py", "scripts/*/*.sh", "models/*.mod", "julia/*.jl", "julia/gocsma_env/Project.toml",
              "julia/gocsma_env/Manifest.toml", "mobps/*.py", "mobps/*.R", "mobps/*.jl"]
META = ["README.md", "LICENSE", "DATA_NOTICE.md", "CITATION.cff", ".zenodo.json", "docs/math_models.md", "docs/experiments.md", "docs/REPRODUCING.md"]
DATA = ["data/*.npz", "data/QTLMAS2010gen.txt", "GOCSMA/tbv.txt",   # no GOCSMA text: its repository has no licence
        "mobps/mobps_*_geno.csv", "mobps/mobps_*_meta.csv"]
RESULTS = ["results/*.csv", "results/*.npz", "results/*.png", "results/figures/*", "results/logs/*.log",
           "results/*/*.csv", "results/*/*.npz"]   # every per-set folder (N sweeps, small sets, floor share, reruns)
PAPER = ["ocs_ma_paper/*.tex", "ocs_ma_paper/generated/*.tex", "ocs_ma_paper/references.bib", "ocs_ma_paper/figures/*",
         "ocs_ma_paper/main.pdf", "ocs_ma_paper/supporting_information.pdf",
         "ocs_ma_paper/additional_file_1.pdf", "ocs_ma_paper/main_jabg_draft.docx"]
EXCLUDE_NAMES = {"build_release_artifact.py"}      # the builder itself is still shipped; nothing excluded by name
EXCLUDE_NAMES = set()


def collect(patterns):
    files = []
    for pat in patterns:
        for p in sorted(ROOT.glob(pat)):
            if p.is_file() and p.name not in EXCLUDE_NAMES and ".venv" not in p.parts:
                files.append(p)
    return files


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_environment(out):
    lines = []
    try:
        import numpy, pandas, amplpy
        lines += [f"python {sys.version.split()[0]}", f"numpy {numpy.__version__}", f"pandas {pandas.__version__}",
                  f"amplpy {amplpy.__version__}"]
    except Exception as e:  # noqa: BLE001
        lines.append(f"python packages: {e}")
    try:
        from amplpy import modules
        lines.append("ampl modules: " + ", ".join(f"{m}" for m in modules.installed()))
    except Exception as e:  # noqa: BLE001
        lines.append(f"ampl modules: {e}")
    for cmd, label in [(["git", "rev-parse", "HEAD"], "git commit"), (["git", "describe", "--always", "--dirty"], "git describe")]:
        try:
            lines.append(f"{label} " + subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True).stdout.strip())
        except Exception:  # noqa: BLE001
            pass
    lines += ["solvers: Gurobi 13.0.1 (AMPL module) and 13.0.3 (gurobipy, reduced solves); HiGHS 1.11 and 1.14.0",
              "R 4.6.0 + MoBPS 1.13.15 (population generation), optiSel (cross-validation)",
              "Julia 1.11 + JuMP/COSMO/SCIP (gocsma_env) for the authentic GOCSMA audit"]
    (out / "environment.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="release/ocs-ma-v1.0.0")
    ap.add_argument("--zip", action="store_true")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    out = ROOT / args.out
    groups = {"code": collect(CODE_GLOBS), "meta": [ROOT / m for m in META if (ROOT / m).exists()],
              "data": collect(DATA), "results": collect(RESULTS), "paper": collect(PAPER)}
    total = 0
    for g, files in groups.items():
        size = sum(f.stat().st_size for f in files)
        total += size
        print(f"{g:8s} {len(files):5d} files {size/1e6:9.1f} MB")
    print(f"{'total':8s} {sum(len(v) for v in groups.values()):5d} files {total/1e6:9.1f} MB")
    if args.dry:
        return
    if out.exists():
        shutil.rmtree(out)
    manifest = []
    for g, files in groups.items():
        for f in files:
            rel = f.relative_to(ROOT)
            if rel.parts[0].lower() == "mobps":      # the docs say mobps/; the folder is MoBPS on this machine
                rel = Path("mobps", *rel.parts[1:])
            dst = out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
            manifest.append((str(rel).replace("\\", "/"), f.stat().st_size, sha256(f)))
    write_environment(out)
    with open(out / "MANIFEST.txt", "w", encoding="utf-8") as fh:
        fh.write("path\tbytes\tsha256\n")
        for rel, size, digest in manifest:
            fh.write(f"{rel}\t{size}\t{digest}\n")
    print(f"written {out} ({len(manifest)} files + environment.txt + MANIFEST.txt)")
    if args.zip:
        archive = shutil.make_archive(str(out), "zip", root_dir=out.parent, base_dir=out.name)
        print(f"zip {archive} {Path(archive).stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
