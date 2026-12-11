(ns comparison.changepoint-regions
  "Matched ordinary, forked-region, and detached-region split/merge runs.

  clojure -M:effect-compiler:changepoint-bench -i experiments/comparison/clj/changepoint_regions.clj -e '(comparison.changepoint-regions/-main \"target/changepoint-regions.edn\")'"
  (:require [clojure.data.json :as json]
            [org.replikativ.foerster.analysis :as analysis]
            [org.replikativ.foerster.choice-compiler :as sites]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.effects :refer [observe sample]]
            [org.replikativ.foerster.runtime.execution :as execution]
            [org.replikativ.foerster.runtime.region :as region]
            [org.replikativ.foerster.terminal-compiler :as terminal]
            [org.replikativ.spindel.core :as sp]
            [org.replikativ.spindel.savepoint :as savepoint])
  (:import [com.sun.management ThreadMXBean]
           [java.lang.management ManagementFactory]))

(sites/install!)
(load-file "experiments/comparison/clj/changepoint.clj")

(def model-source
  '(analysis/model [ys p leaf-sd obs-sd]
                   (let [split-prior (dist/flip p)
                         leaf-prior (dist/normal 0.0 leaf-sd)]
                     (letfn [(segments [lo hi node]
                               (sp/task
                                (if (and (> (- hi lo) 1) (sample split-prior :id [:split node]))
                                  (let [mid (quot (+ lo hi) 2)
                                        left (sp/await (segments lo mid (* 2 node)))
                                        right (sp/await (segments mid hi (inc (* 2 node))))]
                                    (into left right))
                                  [[lo hi (sample leaf-prior :id [:mean node])]])))]
                       (let [leaves (sp/await (segments 0 (count ys) 1))]
                         (doseq [[lo hi mean] leaves]
                           (let [likelihood (dist/normal mean obs-sd)]
                             (doseq [i (range lo hi)]
                               (observe likelihood (nth ys i) :id [:y i]))))
                         (dec (count leaves)))))))

(defn- compile-models []
  (binding [*ns* (the-ns 'comparison.changepoint-regions)]
    (analysis/register-terminal-compiler! nil)
    (let [ordinary (eval model-source)]
      (terminal/install!)
      (try {:ordinary ordinary :compiled (eval model-source)}
           (finally (analysis/register-terminal-compiler! nil))))))

(defn- median [values]
  (let [sorted (vec (sort values)), n (count sorted)]
    (/ (+ (sorted (quot n 2)) (sorted (quot (dec n) 2))) 2.0)))

(defn- trials [run! n draws burn warmups repeats]
  (let [orders [[:ordinary :forked :detached] [:detached :ordinary :forked] [:forked :detached :ordinary]]
        signatures (volatile! {})
        run-round (fn [i]
                    (mapv (fn [mode]
                            (let [row (run! mode n draws burn)
                                  chains (:chains row)
                                  group (if (= :ordinary mode) :ordinary :region)]
                              (if-some [expected (get @signatures group)]
                                (assert (= expected chains) (str "Fixed-seed replay differs for " [n mode]))
                                (vswap! signatures assoc group chains))
                              (dissoc row :chains)))
                          (nth orders (mod i (count orders)))))]
    (clojure.core/run! run-round (range warmups))
    (let [samples (mapcat (fn [i]
                            (let [rows (run-round i)]
                              (prn n i rows)
                              (flush)
                              rows))
                          (range repeats))
          samples (vec samples)]
      {:n n :draws draws :burn burn :proposals (* 4 (+ draws burn))
       :same-region-count-chains true :warmup-rounds warmups :timed-rounds repeats
       :medians (into {} (map (fn [[mode rows]] [mode {:seconds (median (map :seconds rows))
                                                       :bytes (median (map :bytes rows))}]))
                      (group-by :mode samples))
       :samples samples})))

(defn -main [out & [selection]]
  (try
    (let [fixture (json/read-str (slurp "experiments/comparison/data/changepoint.json"))
          fixture (assoc-in fixture ["series" "512"] (vec (apply concat (repeat 4 (get-in fixture ["series" "128"])))))
          model-var (ns-resolve 'comparison.changepoint 'model)
          run-case (ns-resolve 'comparison.changepoint 'run-case)
          {:keys [ordinary compiled]} (compile-models)
          offer region/candidate
          fork savepoint/fork!
          ^ThreadMXBean bean (ManagementFactory/getThreadMXBean)
          _ (.setThreadAllocatedMemoryEnabled bean true)
          selected (case selection
                     "smoke" [[8 32 8 1 2]]
                     "large" [[512 120 30 2 3]]
                     "historical" [[128 1500 500 2 4]]
                     [[8 320 80 6 6] [32 320 80 3 5] [128 320 80 3 6]])]
      (with-open [executor (execution/thread-pool-executor {:threads 1})]
        (let [run! (fn [mode n draws burn]
                     (let [before (.getTotalThreadAllocatedBytes bean)
                           result (with-redefs-fn
                                    (cond-> {model-var (if (= mode :ordinary) ordinary compiled)}
                                      (= mode :forked) (assoc #'region/candidate (constantly nil)))
                                    #(run-case fixture n draws burn executor "split-merge" false))]
                       (assoc result :mode mode :bytes (- (.getTotalThreadAllocatedBytes bean) before))))
              coverage (into {}
                             (map (fn [mode]
                                    (let [forks (volatile! 0)
                                          detached (volatile! 0)]
                                      (with-redefs [savepoint/fork! (fn [& args] (vswap! forks inc) (apply fork args))
                                                    region/candidate (fn [& args]
                                                                       (when-let [outcome (apply offer args)]
                                                                         (vswap! detached inc)
                                                                         outcome))]
                                        (run! mode 8 40 20))
                                      [mode {:forks @forks :detached @detached}])))
                             [:ordinary :forked :detached])]
          (prn :coverage coverage)
          (assert (= 240 (get-in coverage [:detached :detached])) "Expected the native path to evaluate every proposal")
          (assert (zero? (get-in coverage [:detached :forks])) "A detached proposal unexpectedly forked")
          (let [rows (mapv #(apply trials run! %) selected)]
            (spit out (str (pr-str {:java (System/getProperty "java.version")
                                    :workers 1 :coverage coverage :results rows}) "\n"))))))
    (finally (shutdown-agents))))
