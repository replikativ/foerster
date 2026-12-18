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

function prior_step(trace)
    _, sites = get_retval(trace)
    candidate, log_ratio, _ = regenerate(trace, select(rand(sites)))
    _, next_sites = get_retval(candidate)
    # A uniformly selected site has different selection mass when the move
    # adds or deletes choices. Regenerate accounts for prior redraws.
    return candidate, log_ratio + log(length(sites)) - log(length(next_sites))
end

struct LeafConditional
    mean::Float64
    sd::Float64
    can_split::Bool
end

function leaf_conditionals!(laws, ys, lo, hi, node, prior_precision, obs_precision)
    n = hi - lo + 1
    variance = inv(prior_precision + n * obs_precision)
    laws[node] = LeafConditional(variance * obs_precision * sum(@view ys[lo:hi]), sqrt(variance), n > 1)
    if n > 1
        mid = (lo + hi + 1) ÷ 2
        leaf_conditionals!(laws, ys, lo, mid - 1, 2 * node, prior_precision, obs_precision)
        leaf_conditionals!(laws, ys, mid, hi, 2 * node + 1, prior_precision, obs_precision)
    end
    return laws
end

function eligible(choices, laws, nodes)
    leaves = Address[]
    topology = Address[]
    for node in nodes
        left = 2 * node
        right = left + 1
        if has_value(choices, (:mean, node))
            push!(leaves, (:refresh, node))
            laws[node].can_split && push!(topology, (:split, node))
        elseif has_value(choices, (:split, node)) && choices[(:split, node)] &&
                has_value(choices, (:mean, left)) && has_value(choices, (:mean, right))
            push!(topology, (:merge, node))
        end
    end
    return leaves, topology
end

scored_nodes(kind, node) = kind == :split ? (2 * node, 2 * node + 1) : (node,)

function move_logq(leaves, topology, kind, node, values, laws)
    candidates = kind == :refresh ? leaves : topology
    (kind, node) in candidates || return -Inf
    category_p = isempty(topology) ? 1.0 : 0.5
    return log(category_p / length(candidates)) + sum(zip(scored_nodes(kind, node), values)) do (i, x)
        logpdf(normal, x, laws[i].mean, laws[i].sd)
    end
end

function transform_move(choices, kind, node, values, laws)
    updates = choicemap()
    left = 2 * node
    right = left + 1
    if kind == :split
        updates[(:split, node)] = true
        for (child, value) in zip((left, right), values)
            laws[child].can_split && (updates[(:split, child)] = false)
            updates[(:mean, child)] = value
        end
        reverse_kind, reverse_values = :merge, (choices[(:mean, node)],)
    elseif kind == :merge
        updates[(:split, node)] = false
        updates[(:mean, node)] = only(values)
        reverse_kind, reverse_values = :split, (choices[(:mean, left)], choices[(:mean, right)])
    else
        updates[(:mean, node)] = only(values)
        reverse_kind, reverse_values = :refresh, (choices[(:mean, node)],)
    end
    return updates, reverse_kind, reverse_values
end

function split_merge_step(trace, laws, nodes, check)
    choices = get_choices(trace)
    leaves, topology = eligible(choices, laws, nodes)
    kind, node = rand(!isempty(topology) && rand() < 0.5 ? topology : leaves)
    values = map(i -> normal(laws[i].mean, laws[i].sd), scored_nodes(kind, node))
    updates, reverse_kind, reverse_values = transform_move(choices, kind, node, values, laws)
    args = get_args(trace)
    diffs = map(_ -> NoChange(), args)
    candidate, log_joint_delta, _, _ = update(trace, args, diffs, updates)
    next_choices = get_choices(candidate)
    next_leaves, next_topology = eligible(next_choices, laws, nodes)
    log_ratio = log_joint_delta +
        move_logq(next_leaves, next_topology, reverse_kind, node, reverse_values, laws) -
        move_logq(leaves, topology, kind, node, values, laws)
    if check
        @assert isapprox(log_joint_delta, get_score(candidate) - get_score(trace); atol=1e-9)
        reverse_updates, restored_kind, restored_values =
            transform_move(next_choices, reverse_kind, node, reverse_values, laws)
        restored, _, _, _ = update(candidate, args, diffs, reverse_updates)
        @assert get_choices(restored) == choices
        @assert (restored_kind, restored_values) == (kind, values)
    end
    return candidate, log_ratio
end

function sample_chain(args, observations, seed, draws, burn, step)
    Random.seed!(seed)
    trace, _ = generate(changepoint, args, observations)
    counts = Vector{Int}(undef, draws)
    for i in 1:(draws + burn)
        candidate, log_ratio = step(trace)
        if log(rand()) < log_ratio
            trace = candidate
        end
        if i > burn
            counts[i - burn] = first(get_retval(trace))
        end
    end
    return counts
end

function run_case(fixture, n, draws, burn, method, check)
    ys = fixture["series"][string(n)]
    @assert length(ys) == n
    args = (n, fixture["split_probability"], fixture["leaf_prior_sd"], fixture["observation_sd"])
    observations = choicemap()
    for (i, y) in enumerate(ys)
        observations[(:y, i)] = y
    end
    step = if method == "split-merge"
        laws = leaf_conditionals!(Dict{Int, LeafConditional}(), ys, 1, n, 1, inv(args[3]^2), inv(args[4]^2))
        nodes = sort!(collect(keys(laws)))
        trace -> split_merge_step(trace, laws, nodes, check)
    else
        @assert method == "prior"
        prior_step
    end
    start = time_ns()
    chains = [sample_chain(args, observations, seed, draws, burn, step) for seed in SEEDS]
    return Dict("n" => n, "seconds" => (time_ns() - start) / 1e9, "chains" => chains)
end

function main(output, sizes="8,32,128", draws="1500", burn="500", method="prior")
    @assert Threads.nthreads() == 1
    fixture = JSON.parsefile(joinpath(@__DIR__, "..", "data", "changepoint.json"))
    run_case(fixture, 8, 250, 250, method, true)
    cases = map(parse.(Int, split(sizes, ','))) do n
        println("Gen changepoints ", method, " ", n)
        flush(stdout)
        run_case(fixture, n, parse(Int, draws), parse(Int, burn), method, false)
    end
    open(output, "w") do io
        JSON.print(io, Dict("system" => "Gen", "julia" => string(VERSION),
                            "gen" => string(Base.pkgversion(Gen)), "seeds" => SEEDS,
                            "draws" => parse(Int, draws), "burn" => parse(Int, burn),
                            "kernel" => method, "cases" => cases))
    end
end

main(ARGS...)
