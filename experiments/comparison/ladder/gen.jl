using Gen, Random, Statistics, SHA
import JSON

# These two observation laws are not built into Gen.
struct Followup <: Gen.Distribution{Float64} end
const followup = Followup()
Gen.random(::Followup, scale) = min(1.5, scale * sqrt(randexp()))
function Gen.logpdf(::Followup, t, scale)
    0 < t <= 1.5 || return -Inf
    return (t == 1.5 ? 0.0 : log(2t) - 2log(scale)) - (t / scale)^2
end

struct Inflated <: Gen.Distribution{Int} end
const inflated = Inflated()
Gen.random(::Inflated, rate) = rand() < 0.35 ? 0 : Gen.random(poisson, rate)
Gen.logpdf(::Inflated, k, rate) = k == 0 ? log(0.35 + 0.65exp(-rate)) :
    log(0.65) + Gen.logpdf(poisson, k, rate)

@gen function model(name, args, n)
    if name == "radon"
        groups, counties, floors = args
        q = @trace(normal(0.0, 1.0), 1)
        offsets = Float64[]
        for g in 1:groups
            z = @trace(normal(0.0, 0.4), g + 1)
            push!(offsets, z)
        end
        for i in 1:n
            @trace(normal(offsets[counties[i]+1] + q*floors[i], 0.75), (:y, i))
        end
    elseif name == "golf"
        xs, totals = args
        q = @trace(normal(0.0, 1.0), 1)
        b = @trace(normal(0.0, 1.0), 2)
        for i in 1:n
            @trace(binom(totals[i], 1.0 / (1.0 + exp(-(q+b*xs[i])))), (:y, i))
        end
    elseif name == "tracking" || name == "volatility"
        tracking = name == "tracking"
        init, step = tracking ? (1.0, 0.1) : (0.35, 0.15)
        q = 0.0
        for i in 1:n
            q = @trace(normal(q, i == 1 ? init : step), i)
            if !tracking
                @trace(normal(0.0, exp(q)), (:y, i))
            elseif args[1][i]
                @trace(normal(q, 1.0), (:y, i))
            end
        end
    elseif name == "regime"
        p = 0.5
        q = 0.0
        for i in 1:n
            up = @trace(bernoulli(p), i)
            @trace(normal(up ? 0.6 : -0.6, 1.0), (:y, i))
            p = up ? 0.9 : 0.1
            q = Float64(up)
        end
    elseif name == "pulse"
        present = @trace(bernoulli(0.4), 1)
        amp = 0.0
        if present
            amp = @trace(normal(0.0, 1.0), 2)
        end
        for i in 1:n
            @trace(normal(amp * args[1][i], 1.0), (:y, i))
        end
        q = Float64(present)
    else
        q = @trace(normal(0.0, 1.0), 1)
        for i in 1:n
            if name == "decay"
                @trace(normal(exp(-exp(q)*args[1][i]), 0.12), (:y, i))
            elseif name == "survival"
                @trace(followup(exp(q)), (:y, i))
            elseif name == "counts"
                @trace(inflated(exp(q)), (:y, i))
            elseif name == "outliers"
                bad = @trace(bernoulli(0.12), i+1)
                @trace(normal(q * args[1][i], bad ? 3.0 : 0.3), (:y, i))
            else
                error(name)
            end
        end
    end
    return q
end

@gen function walk(tr, i, step)
    @trace(normal(tr[i], step), i)
end

function chain(case, budget, seed)
    Random.seed!(seed)
    name = case["name"]
    args = case["args"]
    ys = last(args)
    obs = choicemap()
    for i in eachindex(ys)
        if name != "tracking" || args[1][i]
            obs[(:y, i)] = ys[i]
        end
    end
    if name == "golf"  # avoid saturation at initialization
        obs[1] = obs[2] = 0.0
    end
    tr, = generate(model, (name, Tuple(args[1:end-1]), length(ys)), obs)
    @assert isfinite(get_score(tr))
    draws = Float64[]
    slots = name == "pulse" ? 2 : case["latents"]
    for iter in 1:budget
        # Fixed selection probabilities. A missing pulse amplitude is a self-loop.
        i = rand(1:slots)
        if has_value(get_choices(tr), i)
            if tr[i] isa Bool
                tr, = mh(tr, select(i))
            else
                tr, = mh(tr, walk, (i, case["step"]))
            end
        end
        if iter > div(budget, 4)
            push!(draws, get_retval(tr))
        end
    end
    return draws
end

function main(src, dst, level, n, repeats, names...)
    budget = parse(Int, n)
    data = read(src)
    digest = bytes2hex(sha256(data))
    rows = filter(r -> r["level"] == level && (isempty(names) || r["name"] in names),
                  JSON.parse(String(data)))
    @assert !isempty(rows) && issubset(names, [r["name"] for r in rows])
    @assert budget >= 8 && parse(Int, repeats) > 0
    open(dst, "w") do out
        for rep in 0:parse(Int, repeats)-1, case in rows
            println(rep, " ", case["name"])
            trial = @timed [chain(case, budget, 41 + 4rep + i) for i in 1:4]
            chains = trial.value
            draws = reduce(vcat, chains)
            @assert all(isfinite, draws)
            row = delete!(copy(case), "args")
            merge!(row, Dict("fixture_sha256"=>digest, "system"=>"gen", "backend"=>"dynamic", "method"=>"rmh",
                             "version"=>string(Base.pkgversion(Gen)), "rep"=>rep, "budget"=>budget,
                             "mean"=>mean(draws), "sd"=>std(draws, corrected=false),
                             "draws"=>length(draws), "chains"=>chains, "seconds"=>trial.time,
                             "allocated_bytes"=>trial.bytes,
                             "status"=>"ok"))
            println(out, JSON.json(row))
            flush(out)
        end
    end
end

main(ARGS...)
