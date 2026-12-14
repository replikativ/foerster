(ns comparison.planning
  "Public inference timing, including analysis, emission and publication.
  The same script runs against the pre-planner source tree."
  (:require [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.benchmark-test :as harness]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [observe sample]]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.foerster.runtime.execution :as execution]))

(def regression
  (a/model [xs ys]
           (let [a (sample (d/normal 0.0 1.0) :id :a)
                 b (sample (d/normal 0.0 1.0) :id :b)]
             (loop [i 0]
               (when (< i (count xs))
                 (observe (d/normal (+ a (* b (nth xs i))) 1.0) (nth ys i) :id [:y i])
                 (recur (inc i))))
             [a b])))

(defn- trial [app method auto? rep]
  (let [opts (merge {:method method :seed [13 rep] :executor (execution/synchronous-executor)}
                    (case method
                      :rmh {:iterations 5000 :burn 1000 :chains 2 :step-size 0.45}
                      :tempered (cond-> {:particles 1000 :proposal :independent}
                                  (not auto?) (assoc :compiled? true))))
        start (System/nanoTime)
        p (harness/run-infer rep #(infer/infer app opts))
        elapsed (/ (- (System/nanoTime) start) 1e6)
        results (mapv m/get-value (m/get-contexts p))]
    {:ms elapsed :seed rep :method method :draws (count results)
     :fingerprint (hash [results (:temperatures p) (m/log-marginal p)])}))

(defn -main [mode]
  (let [xs (vec (take 24 (cycle [-1.0 1.0])))
        app (a/application regression xs (mapv #(+ 0.2 (* 0.7 %)) xs))]
    (doseq [rep (range 10)
            method (if (even? rep) [:rmh :tempered] [:tempered :rmh])]
      (prn (trial app method (= mode "auto") rep)))))
