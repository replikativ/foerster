using Gen
using JSON
using Random

const SEEDS = [17, 31, 73, 101]
const Address = Tuple{Symbol, Int}
const Segment = Tuple{UnitRange{Int}, Float64}

@gen function segments(lo::Int, hi::Int, node::Int, p::Float64, leaf_sd::Float64)
    if hi > lo
        split = @trace(bernoulli(p), (:split, node))
        if split
            mid = (lo + hi + 1) ÷ 2
            left, left_sites = @trace(segments(lo, mid - 1, 2 * node, p, leaf_sd))
            right, right_sites = @trace(segments(mid, hi, 2 * node + 1, p, leaf_sd))
            return vcat(left, right), vcat(Address[(:split, node)], left_sites, right_sites)
        end
    end
    center = @trace(normal(0.0, leaf_sd), (:mean, node))
    sites = hi > lo ? Address[(:split, node), (:mean, node)] : Address[(:mean, node)]
    return Segment[(lo:hi, center)], sites
end

@gen function changepoint(n::Int, p::Float64, leaf_sd::Float64, obs_sd::Float64)
    leaves, sites = @trace(segments(1, n, 1, p, leaf_sd))
    for (indices, center) in leaves
        for i in indices
            @trace(normal(center, obs_sd), (:y, i))
        end
    end
    return length(leaves) - 1, sites
end

function sample_chain(args, observations, seed, draws, burn)
    Random.seed!(seed)
    trace, _ = generate(changepoint, args, observations)
    _, sites = get_retval(trace)
    counts = Vector{Int}(undef, draws)
    for i in 1:(draws + burn)
        candidate, log_ratio, _ = regenerate(trace, select(rand(sites)))
        _, next_sites = get_retval(candidate)
        # A uniformly selected site has different selection mass when the
        # move adds or deletes choices. Regenerate accounts for prior redraws.
        log_ratio += log(length(sites)) - log(length(next_sites))
        if log(rand()) < log_ratio
            trace = candidate
            sites = next_sites
        end
        if i > burn
            counts[i - burn] = first(get_retval(trace))
        end
    end
    return counts
end

function run_case(fixture, n, draws, burn)
    ys = fixture["series"][string(n)]
    @assert length(ys) == n
    args = (n, fixture["split_probability"], fixture["leaf_prior_sd"], fixture["observation_sd"])
    observations = choicemap()
    for (i, y) in enumerate(ys)
        observations[(:y, i)] = y
    end
    start = time_ns()
    chains = [sample_chain(args, observations, seed, draws, burn) for seed in SEEDS]
    return Dict("n" => n, "seconds" => (time_ns() - start) / 1e9, "chains" => chains)
end

function main(output, sizes="8,32,128", draws="1500", burn="500")
    @assert Threads.nthreads() == 1
    fixture = JSON.parsefile(joinpath(@__DIR__, "..", "data", "changepoint.json"))
    run_case(fixture, 8, 250, 250)
    cases = map(parse.(Int, split(sizes, ','))) do n
        println("Gen changepoints ", n)
        flush(stdout)
        run_case(fixture, n, parse(Int, draws), parse(Int, burn))
    end
    open(output, "w") do io
        JSON.print(io, Dict("system" => "Gen", "julia" => string(VERSION),
                            "gen" => string(Base.pkgversion(Gen)), "seeds" => SEEDS,
                            "draws" => parse(Int, draws), "burn" => parse(Int, burn), "cases" => cases))
    end
end

main(ARGS...)
