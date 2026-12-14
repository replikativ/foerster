(ns comparison.ladder-regions
  "Paired ordinary and experimental terminal replay. Run in an isolated JVM."
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]
            [org.replikativ.foerster.runtime.region :as region]
            [org.replikativ.foerster.terminal-compiler :as terminal]))

(load-file "experiments/comparison/ladder/inputs.clj")

(defn- load-models []
  (load-file "experiments/comparison/ladder/foerster.clj")
  (var-get (resolve 'comparison.ladder/models)))

(defn- check-coverage [run]
  (let [candidate region/candidate
        hits (atom 0)
        ordinary (run :ordinary 100 0)
        compiled (with-redefs [region/candidate (fn [& args]
                                                  (when-let [r (apply candidate args)]
                                                    (swap! hits inc)
                                                    r))]
                   (run :regions 100 0))]
    (when-not (and (= :trace (:backend ordinary) (:backend compiled))
                   (= (:chains ordinary) (:chains compiled)) (pos? @hits))
      (throw (ex-info "Expected matching trace draws and detached proposals"
                      {:name (:name ordinary) :hits @hits})))
    (println (:name ordinary) @hits "detached proposals in 400 moves")))

(defn -main [src dst level n rounds]
  (try
    (let [ordinary (load-models)
          _ (terminal/install!)
          optimized (load-models)
          trial (resolve 'comparison.ladder/trial)
          cases (filterv #(and (= level (:level %)) (#{"outliers" "regime" "pulse"} (:name %)))
                         (comparison.ladder-inputs/read-cases src))
          budget (parse-long n)
          reps (parse-long rounds)]
      (assert (and (= 3 (count cases)) (>= budget 8) (pos? reps)))
      (with-open [out (io/writer dst)]
        (doseq [fixture cases]
          (let [run (fn [arm moves rep]
                      (let [models (if (= arm :ordinary) ordinary optimized)]
                        (trial models fixture "rmh" moves rep)))]
            (check-coverage run)
            (dotimes [rep reps]
              (let [arms (if (even? rep) [:ordinary :regions] [:regions :ordinary])
                    results (zipmap arms (mapv #(run % budget rep) arms))]
                (when-not (apply = (map :chains (vals results)))
                  (throw (ex-info "Replay changed the reported chains" {:name (:name fixture) :rep rep})))
                (let [row {:fixture_sha256 (:fixture_sha256 fixture)
                           :name (:name fixture) :level level :rep rep :moves (* 4 budget)
                           :ordinary (get-in results [:ordinary :seconds])
                           :regions (get-in results [:regions :seconds])}]
                  (prn row)
                  (flush)
                  (.write out (str (json/write-str row) "\n"))
                  (.flush out))))))))
    (finally (shutdown-agents))))
