path = joinpath(@__DIR__, "changepoint.jl")
source = replace(read(path, String), r"\nmain\(ARGS\.\.\.\)\s*$" => "")
include_string(Main, source, path)
@assert Threads.nthreads() == 1
fixture = JSON.parsefile(joinpath(@__DIR__, "../data/changepoint.json"))
fixture["series"]["512"] = repeat(fixture["series"]["128"], 4)
run_case(fixture, 8, 250, 250, "split-merge", true)
results = map([(8, 320, 80), (32, 320, 80), (128, 320, 80), (512, 120, 30), (128, 1500, 500)]) do (n, draws, burn)
    run_case(fixture, n, draws, burn, "split-merge", false)
    rows = [run_case(fixture, n, draws, burn, "split-merge", false) for _ in 1:6]
    @assert all(row -> row["chains"] == first(rows)["chains"], rows)
    println(n, " observations, ", 4 * (draws + burn), " proposals ", [row["seconds"] for row in rows])
    Dict("observations" => n, "draws" => draws, "burn" => burn, "seconds" => [row["seconds"] for row in rows])
end
open(only(ARGS), "w") do io
    JSON.print(io, Dict("julia" => string(VERSION), "gen" => string(Base.pkgversion(Gen)),
                        "seeds" => SEEDS, "results" => results))
end
