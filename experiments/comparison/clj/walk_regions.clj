(ns comparison.walk-regions
  "Full-trace comparison. Load with -M:effect-compiler from the repo root."
  (:require [org.replikativ.foerster.analysis :as analysis]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.effects :refer [observe sample]]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.foerster.runtime.region :as region]
            [org.replikativ.foerster.terminal-compiler :as compiler]
            [org.replikativ.spindel.core :as sp]))

(def golf
  '(analysis/model [xs ns ys]
                   (let [a (sample (dist/normal 0.0 1.0) :id :a)
                         b (sample (dist/normal 0.0 1.0) :id :b)]
                     (loop [i 0]
                       (when (< i (count xs))
                         (observe (dist/binomial (nth ns i) (/ 1.0 (+ 1.0 (Math/exp (- (+ a (* b (nth xs i))))))))
                                  (nth ys i) :id [:putt i])
                         (recur (inc i))))
                     {:a a :b b})))

(defn- run-case [factory n]
  (let [root (sp/world)]
    (try
      (sp/with-world root
        (let [t (System/nanoTime)
              posterior (sp/value (infer/infer factory {:method :rmh :iterations n :chains 1
                                                        :step-size 0.02 :seed 17 :world-policy :fresh})
                                  180000 ::timeout)
              seconds (/ (- (System/nanoTime) t) 1e9)]
          (assert (not= ::timeout posterior))
          {:seconds seconds :draws (mapv (juxt m/get-value m/get-trace) (m/get-contexts posterior))}))
      (finally
        (sp/release-world! root)
        (assert (sp/await-complete root 30000 false))))))

(defn -main [& [iterations]]
  (let [n (parse-long (or iterations "1000"))
        {:keys [x y] nsizes :n} (:golf (read-string (slurp "experiments/comparison/data/workloads.edn")))
        compile! (fn [] (let [f (binding [*ns* (the-ns 'comparison.walk-regions)] (eval golf))]
                          #(f x nsizes y)))
        ordinary (compile!)
        _ (compiler/install!)
        scored (compile!)
        hits (atom 0)
        score region/walk-ratio]
    (try
      (with-redefs [region/walk-ratio (fn [& args]
                                        (when-let [r (apply score args)] (swap! hits inc) r))]
        (assert (= (:draws (run-case ordinary 150)) (:draws (run-case scored 150))))
        (assert (= 150 @hits)))
      (doseq [i (range 6)]
        (let [[a b] (if (even? i) [ordinary scored] [scored ordinary])
              r (run-case a n)
              s (run-case b n)]
          (assert (= n (count (:draws r))))
          (assert (= (:draws r) (:draws s)))
          (prn (zipmap (if (even? i) [:ordinary :scored] [:scored :ordinary]) (map :seconds [r s])))
          (flush)))
      (finally (shutdown-agents)))))

(defn full-golf []
  (compiler/install!)
  (let [model (binding [*ns* (the-ns 'comparison.walk-regions)] (eval golf))
        {:keys [x y] nsizes :n} (:golf (read-string (slurp "experiments/comparison/data/workloads.edn")))]
    (try
      (doseq [compiled? [false true false true]]
        (let [root (sp/world)]
          (try
            (sp/with-world root
              (let [t (System/nanoTime)
                    posterior (sp/value (infer/infer #(model x nsizes y)
                                                     (cond-> {:method :rmh :iterations 22000 :burn 2000
                                                              :chains 4 :step-size 0.02 :seed 17
                                                              :world-policy :fresh}
                                                       compiled? (assoc :compiled? true)))
                                        240000 ::timeout)
                    elapsed (/ (- (System/nanoTime) t) 1e9)]
                (assert (not= posterior ::timeout))
                (let [draws (m/get-contexts posterior)]
                  (assert (= 80000 (count draws)))
                  (prn {:compact compiled? :seconds elapsed
                        :mean-a (/ (reduce + (map (comp :a m/get-value) draws)) (count draws))})
                  (flush))))
            (finally
              (sp/release-world! root)
              (assert (sp/await-complete root 30000 false))))))
      (finally (shutdown-agents)))))
