;; Run from the Spindel chunk experiment checkout using its :chunk-experiment alias.
;; An immutable forcing series drives a nonlinear state transition. Only the
;; terminal state and accumulated squared error are observed.
(require '[org.replikativ.spindel.core :as sp]
         '[org.replikativ.spindel.experiment.chunks :as pages])
(load-file "dev/scripts/weekly-perf/common.clj")

(def inputs (mapv #(Math/sin (* 0.01 %)) (range 5000)))
(defn transition [[x error] u]
  (let [x (+ (* 0.91 (double x)) (* 0.08 (double u)) (* 0.01 (Math/tanh x)))
        residual (- x u)]
    [x (+ error (* residual residual))]))
(def initial [0.0 0.0])

(doseq [substeps [1 64]]
  (let [step (fn [state u]
               (loop [s state i substeps]
                 (if (zero? i) s (recur (transition s u) (dec i)))))
        expected (reduce step initial inputs)]
    (doseq [mode [:host :single 8 32 128 :positions]]
      (let [m (weekly-perf.common/measure
               {:operations (count inputs) :warmup 12 :repeats 15
                :setup #(sp/world)
                :validate (fn [_ v] (assert (= v expected)))
                :cleanup (fn [w] (sp/release-world! w)
                           (assert (true? (sp/await-complete w 10000 :timeout))))}
               (fn [w]
                 (sp/with-world w
                   (if (= mode :host)
                     (reduce step initial inputs)
                     (sp/value
                      (case mode
                        :single (sp/reduce step initial inputs)
                        :positions (sp/reduce step initial (pages/elements (pages/vector-pages inputs 128)))
                        (pages/fold-pages step initial (pages/vector-pages inputs mode)))
                      10000 :timeout)))))]
        (prn substeps mode (/ (:median-elapsed-ns m) 1e6) (:median-jvm-thread-allocated-bytes m))))))
