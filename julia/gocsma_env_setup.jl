import Pkg
Pkg.activate(joinpath(dirname(@__FILE__), "gocsma_env"))
Pkg.add(["JuMP", "COSMO", "SCIP"])
Pkg.precompile()
println("gocsma_env ready")
