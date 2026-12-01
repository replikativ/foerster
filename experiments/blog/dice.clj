;; The two-dice examples in the simm.is post, under exact enumeration: a hard
;; constraint (the sum is 7) and a soft one (a noisy reading of 7).
;; Usage, from the repository root: clojure -M experiments/blog/dice.clj
(require '[org.replikativ.foerster.core :as infer]
         '[org.replikativ.foerster.dist :as dist]
         '[org.replikativ.foerster.effects :refer [sample observe factor]]
         '[org.replikativ.foerster.measure :as m]
         '[org.replikativ.foerster.weights :as weights]
         '[org.replikativ.spindel.core :as spindel :refer [task]])
(defn release!
  "Release `world`; it must complete within a minute."
  [world]
  (spindel/release-world! world)
  (when-not (spindel/await-complete world 60000 false)
    (throw (ex-info "The world did not complete within a minute of its release" {}))))
(defn posterior [make]
  (let [world (spindel/world)
        ms (try (binding [spindel/*world* world] (spindel/value (infer/infer make {:method :enumerate})))
                (catch Throwable t
                  (try (release! world) (catch Throwable e (.addSuppressed t e)))
                  (throw t)))
        _ (release! world)
        ps (m/get-particles ms) ws (weights/normalize-log-weights (mapv second ps))]
    (->> (map (fn [[p _] w] [(m/get-value p) w]) ps ws)
         (reduce (fn [acc [v w]] (update acc v (fnil + 0.0) w)) {})
         (filter (comp pos? second)) (sort-by first) (mapv (fn [[v w]] [v (/ (Math/round (* 1000 w)) 1000.0)])))))
;; hard constraint: the dice sum to 7
(defn dice-hard []
  (task (let [a (sample (dist/uniform-discrete 1 7) :id :a)
              b (sample (dist/uniform-discrete 1 7) :id :b)]
          (factor (if (= 7 (+ a b)) 0.0 ##-Inf))
          [a b])))
;; soft constraint: a noisy sensor read 7
(defn dice-soft []
  (task (let [a (sample (dist/uniform-discrete 1 7) :id :a)
              b (sample (dist/uniform-discrete 1 7) :id :b)]
          (observe (dist/normal (+ a b) 1.0) 7.0 :id :reading)
          (+ a b))))
(defn dice-soft-a []
  (task (let [a (sample (dist/uniform-discrete 1 7) :id :a)
              b (sample (dist/uniform-discrete 1 7) :id :b)]
          (observe (dist/normal (+ a b) 1.0) 7.0 :id :reading)
          a)))
(prn :hard (posterior dice-hard))
(prn :soft-sum (posterior dice-soft))
(prn :soft-a (posterior dice-soft-a))
(shutdown-agents) (System/exit 0)
