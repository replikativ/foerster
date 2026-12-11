(ns comparison.changepoint-regions
  "Matched ordinary, forked, detached and selective region split/merge runs.

  clojure -M:effect-compiler:changepoint-bench -i experiments/comparison/clj/changepoint_regions.clj -e '(comparison.changepoint-regions/-main \"target/changepoint-regions.edn\")'"
  (:require [clojure.data.json :as json]
            [org.replikativ.foerster.analysis :as analysis]
            [org.replikativ.foerster.choice-compiler :as sites]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.effects :refer [observe sample]]
            [org.replikativ.foerster.moves.involutive :as involutive]
            [org.replikativ.foerster.random :as random]
            [org.replikativ.foerster.runtime.execution :as execution]
            [org.replikativ.foerster.runtime.region :as region]
            [org.replikativ.foerster.runtime.trace :as trace]
            [org.replikativ.foerster.terminal-compiler :as terminal]
            [org.replikativ.spindel.core :as sp]
            [org.replikativ.spindel.savepoint :as savepoint])
  (:import [com.sun.management ThreadMXBean]
           [java.lang.management ManagementFactory]
           [java.util.concurrent.atomic LongAdder]))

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
                                  [[lo hi (sample leaf-prior :id [:mean node])]])))
                             (score-leaf [lo hi mean]
                               (sp/task
                                (let [likelihood (dist/normal mean obs-sd)]
                                  (doseq [i (range lo hi)]
                                    (observe likelihood (nth ys i) :id [:y i])))))]
                       (let [leaves (sp/await (segments 0 (count ys) 1))]
                         (doseq [[lo hi mean] leaves]
                           (sp/await (score-leaf lo hi mean)))
                         (dec (count leaves)))))))

(def named-model-source
  '(analysis/model [ys p leaf-sd obs-sd]
                   (let [split-prior (dist/flip p)
                         leaf-prior (dist/normal 0.0 leaf-sd)
                         leaves (sp/await (comparison.changepoint-helpers/segments 0 (count ys) 1 split-prior leaf-prior))]
                     (doseq [[lo hi mean] leaves]
                       (sp/await (comparison.changepoint-helpers/score-leaf lo hi mean ys obs-sd)))
                     (dec (count leaves)))))

(defn- compile-models []
  (binding [*ns* (the-ns 'comparison.changepoint-regions)]
    (analysis/register-terminal-compiler! nil)
    (let [ordinary (eval model-source)]
      (terminal/install!)
      (try (load-file "experiments/comparison/clj/changepoint_helpers.clj")
           {:ordinary ordinary
            :compiled (binding [terminal/*reuse-subcalls* false] (eval model-source))
            :selective (eval model-source)
            :named (eval named-model-source)}
           (finally (analysis/register-terminal-compiler! nil))))))

(defn- median [values]
  (let [sorted (vec (sort values)), n (count sorted)]
    (/ (+ (sorted (quot n 2)) (sorted (quot (dec n) 2))) 2.0)))

(defn- timed [f [^LongAdder calls ^LongAdder ns]]
  (fn [& args]
    (let [start (System/nanoTime)]
      (try (apply f args)
           (finally
             (.add ns (- (System/nanoTime) start))
             (.increment calls))))))

(defn costs!
  "Instrument the 8-observation kernel. Timers are inclusive and can overlap."
  [out]
  (try
    (let [fixture (json/read-str (slurp "experiments/comparison/data/changepoint.json"))
          model-var (ns-resolve 'comparison.changepoint 'model)
          split-merge-var (ns-resolve 'comparison.changepoint 'split-merge)
          split-merge @split-merge-var
          run-case (ns-resolve 'comparison.changepoint 'run-case)
          stages {:candidate #'region/candidate :rng-generator #'random/generator
                  :derive-seed #'savepoint/derive-seed :trace-output #'trace/legacy-trace
                  :replay-terms #'involutive/replay-terms :summarize #'trace/with-proposal-summary}
          kernel-stages [:propose :involution :log-q]]
      (with-open [executor (execution/thread-pool-executor {:threads 1})]
        (with-redefs-fn
          {model-var (:compiled (compile-models))}
          #(let [rows (mapv
                       (fn [method]
                         (let [run (fn [] (run-case fixture 8 320 80 executor method false))
                               profiles (into {} (map (fn [name] [name [(LongAdder.) (LongAdder.)]]))
                                              (concat (keys stages) kernel-stages))
                               reset! (fn [] (doseq [^LongAdder x (mapcat val profiles)] (.reset x)))
                               wrap-kernel (fn [& args]
                                             (reduce (fn [kernel name]
                                                       (update kernel name timed (get profiles name)))
                                                     (apply split-merge args) kernel-stages))
                               links (into {split-merge-var wrap-kernel}
                                           (map (fn [[name v]] [v (timed @v (get profiles name))])) stages)]
                           (dotimes [_ 8] (run))
                           (let [trials (mapv (fn [_]
                                                (let [baseline (run)
                                                      _ (reset!)
                                                      measured (with-redefs-fn links run)]
                                                  (assert (= (:chains baseline) (:chains measured)))
                                                  {:baseline-ms (* 1000 (:seconds baseline))
                                                   :instrumented-ms (* 1000 (:seconds measured))
                                                   :stages (into {} (map (fn [[k [^LongAdder calls ^LongAdder ns]]]
                                                                           [k {:calls (.sum calls) :ms (/ (.sum ns) 1e6)}]))
                                                                 profiles)}))
                                              (range 6))]
                             {:method method :observations 8 :proposals 1600
                              :median-ms (median (map :baseline-ms trials))
                              :median-stage-ms (into {} (map (fn [s] [s (median (map (fn [trial] (get-in trial [:stages s :ms])) trials))]))
                                                     (keys profiles))
                              :trials trials})))
                       ["refresh" "split-merge"])]
             (spit out (str (pr-str rows) "\n"))
             (doseq [row rows] (prn (dissoc row :trials)))))))
    (finally (shutdown-agents))))

(defn- trials [run! modes n draws burn warmups repeats]
  (let [signatures (volatile! {})
        run-round (fn [i]
                    (let [[head tail] (split-at (mod i (count modes)) modes)]
                      (mapv (fn [mode]
                              (let [row (run! mode n draws burn)
                                    chains (:chains row)
                                    group (if (= :ordinary mode) :ordinary :region)]
                                (if-some [expected (get @signatures group)]
                                  (assert (= expected chains) (str "Fixed-seed replay differs for " [n mode]))
                                  (vswap! signatures assoc group chains))
                                (dissoc row :chains)))
                            (concat tail head))))]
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
          {:keys [ordinary compiled selective named]} (compile-models)
          edits? (contains? #{"edits" "edits-smoke" "edits-long"} selection)
          modes (if edits? [:selective :indexed :named :named-indexed] [:ordinary :forked :detached :selective])
          offer region/candidate
          fork savepoint/fork!
          ^ThreadMXBean bean (ManagementFactory/getThreadMXBean)
          _ (.setThreadAllocatedMemoryEnabled bean true)
          selected (case selection
                     "edits" [[8 320 80 6 6] [32 320 80 3 6] [128 320 80 3 6] [512 120 30 3 6]]
                     "edits-smoke" [[8 32 8 1 2]]
                     "edits-long" [[128 1500 500 2 4]]
                     "smoke" [[8 32 8 1 2]]
                     "large" [[512 120 30 2 3]]
                     "historical" [[128 1500 500 2 4]]
                     "selective" [[8 320 80 6 6] [32 320 80 3 5] [128 320 80 3 6] [512 120 30 2 4]]
                     [[8 320 80 6 6] [32 320 80 3 5] [128 320 80 3 6]])]
      (with-open [executor (execution/thread-pool-executor {:threads 1})]
        (let [run! (fn [mode n draws burn]
                     (let [before (.getTotalThreadAllocatedBytes bean)
                           result (with-redefs-fn
                                    (cond-> {model-var (case mode :ordinary ordinary (:selective :indexed) selective
                                                             (:named :named-indexed) named compiled)}
                                      (= mode :forked) (assoc #'region/candidate (constantly nil)))
                                    #(run-case fixture n draws burn executor
                                               (if (#{:indexed :named-indexed} mode) "indexed" "split-merge") false
                                               {:pointwise? (= "edits-smoke" selection)}))]
                       (assoc result :mode mode :bytes (- (.getTotalThreadAllocatedBytes bean) before))))
              coverage (into {}
                             (map (fn [mode]
                                    (let [forks (volatile! 0)
                                          detached (volatile! 0)
                                          reused (volatile! 0)]
                                      (with-redefs [savepoint/fork! (fn [& args] (vswap! forks inc) (apply fork args))
                                                    region/candidate (fn [& args]
                                                                       (when-let [outcome (apply offer args)]
                                                                         (vswap! detached inc)
                                                                         (vswap! reused + (region/reused-observations outcome))
                                                                         outcome))]
                                        (run! mode 8 40 20))
                                      [mode {:forks @forks :detached @detached :reused-observations @reused}])))
                             modes)]
          (prn :coverage coverage)
          (doseq [mode (remove #{:ordinary :forked} modes)]
            (assert (= 240 (get-in coverage [mode :detached])) [mode coverage])
            (assert (zero? (get-in coverage [mode :forks])) [mode coverage]))
          (doseq [mode (if edits? modes [:selective])]
            (assert (pos? (get-in coverage [mode :reused-observations])) [mode coverage]))
          (let [rows (mapv #(apply trials run! modes %) selected)]
            (spit out (str (pr-str {:java (System/getProperty "java.version")
                                    :workers 1 :coverage coverage :results rows}) "\n"))))))
    (finally (shutdown-agents))))
