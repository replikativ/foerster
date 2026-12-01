;; The fix for the demand model's Metropolis–Hastings failure in the simm.is post:
;; particle Gibbs, four chains, checked with the same R-hat and bulk ESS.
;; Usage, from the repository root: clojure -M experiments/blog/particle_gibbs.clj out.edn
(ns demand-fix
  (:require [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.diagnostics :as d]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.effects :refer [observe sample]]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.foerster.weights :as weights]
            [org.replikativ.foerster.random :as random]
            [org.replikativ.spindel.core :as spindel :refer [task]]))

(def weeks [110 108 106 115 114 97 118 97 135 114 105 128 105 101 107 115 112 103 103 98])

(defn demand [weeks drift]
  (task
   (loop [t 0
          level (sample (dist/normal 100.0 20.0) :id [:level 0])]
     (observe (dist/normal level 8.0) (nth weeks t) :id [:y t])
     (if (= (inc t) (count weeks))
       level
       (recur (inc t)
              (sample (dist/normal level drift) :id [:level (inc t)]))))))

(defn sweep-means
  "The weighted mean of `f` within each sweep of `particles` particles."
  [measure particles f burn]
  (let [ps (m/get-particles measure)]
    (->> (partition particles ps)
         (drop burn)
         (mapv (fn [sweep]
                 (let [ws (weights/normalize-log-weights (mapv second sweep))]
                   (reduce + (map (fn [[p _] w] (* w (double (f p)))) sweep ws))))))))

(defn in-world
  "`(f)` with a new world bound. The world is then released and must
  complete within a minute. A failure of `f` is rethrown, with a failed
  release attached to it as suppressed."
  [f]
  (let [world (spindel/world)
        release! #(do (spindel/release-world! world)
                      (when-not (spindel/await-complete world 60000 false)
                        (throw (ex-info "The world did not complete within a minute of its release" {}))))
        r (try (binding [spindel/*world* world] (f))
               (catch Throwable t
                 (try (release!) (catch Throwable e (.addSuppressed t e)))
                 (throw t)))]
    (release!)
    r))

(defn timed-value
  "[v s]: the value `v` of the task `(make)` and the seconds from its
  creation until `spindel/value` returned."
  [make]
  (let [t0 (System/nanoTime)
        v (spindel/value (make))]
    [v (/ (- (System/nanoTime) t0) 1e9)]))

(defn chains [method particles sweeps burn]
  (vec (for [seed [1 2 3 4]]
         (do (random/set-seed! seed)
             (let [[measure s] (in-world #(timed-value (fn [] (infer/infer (fn [] (demand weeks 4.0))
                                                                           {:method method :particles particles
                                                                            :iterations sweeps}))))]
               {:final (sweep-means measure particles m/get-value burn)
                :week0 (sweep-means measure particles #(m/site-value % [:level 0]) burn)
                :s s})))))

(defn report [cs]
  (let [final (mapv :final cs) week0 (mapv :week0 cs)
        all (apply concat final)]
    {:mean (/ (reduce + all) (count all))
     :rhat (d/rhat final) :ess-bulk (d/ess-bulk final)
     :week0-rhat (d/rhat week0) :week0-ess (d/ess-bulk week0)
     :draws (count all) :s (reduce + (map :s cs))}))

(defn -main [out]
  (let [r {:pgibbs (report (chains :pgibbs 50 600 100))}]
    (spit out (pr-str r)) (prn r)
    (shutdown-agents) (System/exit 0)))

(apply -main *command-line-args*)
