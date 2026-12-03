# =============================================================================
# Authentic-GOCSMA leakage audit: run the published pipeline, measure what it
# never reports.
# =============================================================================
# Faithful adaptation of GOCSMA/GOCSMAQTLMAS.jl (Waldmann 2025): identical
# VanRaden-1 G construction, identical COSMO stage-1 OCS model, identical
# SCIP stage-2 mate-allocation models (binary M_cap=1 and integer M_cap=3),
# identical rho thresholding. Changes: local file paths, no plotting, a
# theta loop, and one added post-hoc metric per plan, the realised
# parental half-coancestry 0.5 w' G w of the mating plan, where
# w_k = (matings of parent k) / (2 * total matings). GOCSMA reports
# pair-based future coancestry and gain, never realised w'Gw, so any
# drift of the stage-2 marginals away from the stage-1 OCS solution
# (which is what the theta constraint actually bounded) is invisible
# in its published outputs.
#
# Usage:
#   julia --project=julia/gocsma_env julia/audit_gocsma_julia.jl [theta ...]   (from the repository root)
#   (default thetas: 0.005 0.0075 0.01 0.015 0.02 0.03)
#
# Writes results/gocsma_julia_audit.csv and per-solve solver logs
# (COSMO verbose + verbose_timing; SCIP default display) at
#   results/logs/gocsma_julia_stage1_<theta>.log
#   results/logs/gocsma_julia_ma_<variant>_<theta>.log
# Solver settings are otherwise GOCSMA defaults; logging is stdout capture
# only and does not alter the models or the search.
# =============================================================================

using DelimitedFiles, Statistics, Printf
using JuMP, LinearAlgebra, COSMO, SCIP

root = dirname(dirname(@__FILE__))  # repository root (file lives in julia/)

println("loading data")
tbvdata = readdlm(joinpath(root, "GOCSMA", "tbv.txt"), ',')
gender = tbvdata[:, 2]
s = gender .== 1
d = gender .== 0
uhat = Float64.(tbvdata[:, 5])
X = readdlm(joinpath(root, "data", "QTLMAS2010gen.txt"), ',')

n = size(X)[1]

# VanRaden-1 G, verbatim from GOCSMAQTLMAS.jl
l = size(X)[2]
Nmat = X .- 1
p = sum(X; dims=1) ./ (n * 2)
Z = Nmat .- 2 * (p .- 0.5)
G = (Z * Z') ./ (2 * sum(p .* (1 .- p)))
println("G built: $(n)x$(n)")

thetas = isempty(ARGS) ? [0.005, 0.0075, 0.01, 0.015, 0.02, 0.03] :
         parse.(Float64, ARGS)

logdir = joinpath(root, "results", "logs")
mkpath(logdir)
thetatag(theta) = replace(string(theta), "." => "p")
logpath(name, theta) = joinpath(logdir, "gocsma_julia_$(name)_$(thetatag(theta)).log")

# Run f() with stdout/stderr captured (fd-level, so SCIP's C output lands
# there too) into `path`; return f()'s value.
function with_log(f, path)
    local ret
    open(path, "w") do io
        redirect_stdio(stdout=io, stderr=io) do
            ret = f()
            flush(io)
        end
    end
    return ret
end

tryget(f, default=NaN) = try f() catch; default end

rows = String[]
push!(rows, "variant,theta,total_matings,real_parental,drift_abs,drift_rel_pct,avg_pair_a,genetic_gain,sires_used,max_sire_use,dams_used,max_dam_use,stage1_obj,stage1_status,stage1_iters,stage1_time_s,stage2_status,stage2_gap,stage2_nodes,stage2_time_s")

function realised_parental(nmatdam, nmatsire, damidx, sireidx, total)
    w = zeros(n)
    w[damidx] .= nmatdam ./ (2 * total)
    w[sireidx] .= nmatsire ./ (2 * total)
    return 0.5 * dot(w, G * w)
end

for theta in thetas
    println("\n=== theta = $theta ===")
    # Stage 1: COSMO OCS, verbatim model
    mG = JuMP.Model(COSMO.Optimizer)
    set_optimizer_attribute(mG, "verbose", true)
    set_optimizer_attribute(mG, "verbose_timing", true)
    @variable(mG, c[1:n] >= 0)
    @objective(mG, Max, dot(uhat, c))
    @constraint(mG, sum(d[i] * c[i] for i in 1:n) == 0.5)
    @constraint(mG, sum(s[i] * c[i] for i in 1:n) == 0.5)
    @constraints(mG, begin
        sum(c[i] * G[i, j] * c[j] for i = 1:n, j = 1:n) / 2 <= theta
    end)
    t0 = time()
    log1 = logpath("stage1", theta)
    with_log(log1) do
        println("# COSMO stage-1 OCS, theta=$theta, n=$n"); flush(stdout)
        JuMP.optimize!(mG)
        println("# termination: ", termination_status(mG),
                "  objective: ", objective_value(mG))
    end
    stat = string(termination_status(mG))
    obj = objective_value(mG)
    it1 = tryget(() -> unsafe_backend(mG).results.iter)
    tm1 = tryget(() -> solve_time(mG))
    println("stage 1 (COSMO): $(round(time()-t0, digits=1))s, $stat, obj=$obj, iters=$it1  [log: $(basename(log1))]")
    contrG = JuMP.value.(c)

    # rho thresholding, verbatim
    rho = 0.0001
    selcontrind = contrG .> rho
    indseq = 1:n
    selind = indseq[selcontrind]
    damselindG = selind[d[selind].==1]
    sireselindG = selind[s[selind].==1]
    nd = size(damselindG)[1]
    ns = size(sireselindG)[1]
    println("selected: $ns sires, $nd dams")

    H = zeros(nd, ns)
    for i in 1:nd, j in 1:ns
        H[i, j] = G[damselindG[i], sireselindG[j]]
    end
    kappad = 3
    kappas = 0
    c_s = contrG[sireselindG]
    c_d = contrG[damselindG]

    for (variant, mcap) in (("GOCSMA-bin", 1), ("GOCSMA-int", 3))
        mall = Model(SCIP.Optimizer)
        if mcap == 1
            @variable(mall, M[1:nd, 1:ns], Bin)
        else
            @variable(mall, 0 <= M[1:nd, 1:ns] <= mcap, Int)
        end
        @constraint(mall, [i in 1:nd], sum(M[i, j] for j in 1:ns) <= kappad)
        @constraint(mall, [j in 1:ns], sum(M[i, j] for i in 1:nd) >= kappas)
        @objective(mall, Min, c_d' * (H .* M) * c_s)
        t0 = time()
        log2 = logpath("ma_$(variant)", theta)
        with_log(log2) do
            println("# SCIP stage-2 mate allocation, variant=$variant, M_cap=$mcap, theta=$theta, nd=$nd, ns=$ns"); flush(stdout)
            optimize!(mall)
            println("# termination: ", termination_status(mall),
                    "  objective: ", objective_value(mall))
        end
        stat2 = string(termination_status(mall))
        gap2 = tryget(() -> relative_gap(mall))
        nod2 = tryget(() -> node_count(mall))
        tm2 = tryget(() -> solve_time(mall))
        matsel = round.(Int, value.(M))
        nmatdam = round.(Int, sum.(eachrow(matsel)))
        nmatsire = round.(Int, sum.(eachcol(matsel)))
        total = sum(matsel)
        pair_a = sum(matsel .* H) / total
        sum_parents = sum(uhat[damselindG] .* nmatdam) +
                      sum(uhat[sireselindG] .* nmatsire)
        gain = sum_parents / (2 * total) - mean(uhat)
        rp = realised_parental(nmatdam, nmatsire, damselindG, sireselindG,
                               total)
        drift = rp - theta
        @printf("%s (SCIP %.1fs, %s, gap=%.2e, nodes=%s): total=%d real_par=%.5f drift=%+.1f%% gain=%.4f max_dam=%d  [log: %s]
",
                variant, time() - t0, stat2, gap2, string(nod2), total, rp,
                100 * drift / theta, gain, maximum(nmatdam), basename(log2))
        push!(rows, join([variant, theta, total, rp, drift,
                          100 * drift / theta, pair_a, gain,
                          count(>(0), nmatsire), maximum(nmatsire),
                          count(>(0), nmatdam), maximum(nmatdam),
                          obj, stat, it1, tm1, stat2, gap2, nod2, tm2], ","))
    end
end

out = get(ENV, "GOCSMA_AUDIT_OUT", joinpath(root, "results", "gocsma_julia_audit.csv"))
open(out, "w") do io
    for r in rows
        println(io, r)
    end
end
println("\nsaved -> $out")
