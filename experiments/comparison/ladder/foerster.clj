(ns comparison.ladder
  "Public inference with shared JSON fixtures. See ladder/README.md."
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.benchmark-test :as harness]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.diagnostics :as diag]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [observe sample]]
            [org.replikativ.foerster.runtime.execution :as execution]))

(load-file "experiments/comparison/ladder/inputs.clj")

(def radon
  (a/model [groups counties floors ys]
           (let [b (sample (d/normal 0.0 1.0) :id :floor)
                 offsets (loop [i 0 acc []]
                           (if (< i groups)
                             (recur (inc i) (conj acc (sample (d/normal 0.0 0.4) :id [:county i])))
                             acc))]
             (loop [i 0]
               (when (< i (count ys))
                 (let [mu (+ (nth offsets (nth counties i)) (* b (nth floors i)))]
                   (observe (d/normal mu 0.75) (nth ys i) :id [:y i]))
                 (recur (inc i))))
             b)))

(def volatility
  (a/model [ys]
           (loop [i 0 h 0.0]
             (if (< i (count ys))
               (let [v (sample (d/normal h (if (= i 0) 0.35 0.15)) :id [:h i])]
                 (observe (d/normal 0.0 (Math/exp v)) (nth ys i) :id [:y i])
                 (recur (inc i) v))
               h))))

(def golf
  (a/model [xs ns ys]
           (let [a (sample (d/normal 0.0 1.0) :id :a)
                 b (sample (d/normal 0.0 1.0) :id :b)]
             (loop [i 0]
               (when (< i (count xs))
                 (observe (d/binomial-logit (nth ns i) (+ a (* b (nth xs i)))) (nth ys i) :id [:y i])
                 (recur (inc i))))
             a)))

(def tracking
  (a/model [seen ys]
           (loop [i 0 x 0.0]
             (if (< i (count ys))
               (let [v (sample (d/normal x (if (= i 0) 1.0 0.1)) :id [:x i])]
                 (when (nth seen i)
                   (observe (d/normal v 1.0) (nth ys i) :id [:y i]))
                 (recur (inc i) v))
               x))))

(def decay
  (a/model [ts ys]
           (let [x (sample (d/normal 0.0 1.0) :id :log-rate)
                 rate (Math/exp x)]
             (loop [i 0]
               (when (< i (count ys))
                 (observe (d/normal (Math/exp (- (* rate (nth ts i)))) 0.12) (nth ys i) :id [:y i])
                 (recur (inc i))))
             x)))

(def survival
  (a/model [ts]
           (let [x (sample (d/normal 0.0 1.0) :id :log-scale)
                 law (d/censored (d/weibull 2.0 (Math/exp x)) 0.0 1.5)]
             (loop [i 0]
               (when (< i (count ts))
                 (observe law (nth ts i) :id [:y i])
                 (recur (inc i))))
             x)))

(def inflated
  (a/model [ys]
           (let [x (sample (d/normal 0.0 1.0) :id :log-rate)
                 law (d/zero-inflated 0.35 (d/poisson (Math/exp x)))]
             (loop [i 0]
               (when (< i (count ys))
                 (observe law (nth ys i) :id [:y i])
                 (recur (inc i))))
             x)))

(def outliers
  (a/model [xs ys]
           (let [b (sample (d/normal 0.0 1.0) :id :slope)]
             (loop [i 0]
               (when (< i (count ys))
                 (let [bad (sample (d/flip 0.12) :id [:bad i])]
                   (observe (d/normal (* b (nth xs i)) (if bad 3.0 0.3)) (nth ys i) :id [:y i]))
                 (recur (inc i))))
             b)))

(def regime
  (a/model [ys]
           (loop [i 0 p 0.5]
             (let [up (sample (d/flip p) :id [:up i])]
               (observe (d/normal (if up 0.6 -0.6) 1.0) (nth ys i) :id [:y i])
               (if (< (inc i) (count ys))
                 (recur (inc i) (if up 0.9 0.1))
                 (if up 1.0 0.0))))))

(def pulse
  (a/model [xs ys]
           (let [present (sample (d/flip 0.4) :id :present)
                 amp (if present (sample (d/normal 0.0 1.0) :id :amplitude) 0.0)]
             (loop [i 0]
               (when (< i (count ys))
                 (observe (d/normal (* amp (nth xs i)) 1.0) (nth ys i) :id [:y i])
                 (recur (inc i))))
             (if present 1.0 0.0))))

(def models
  {"radon" radon "volatility" volatility "golf" golf "tracking" tracking "decay" decay
   "survival" survival "counts" inflated "outliers" outliers "regime" regime "pulse" pulse})

(defn- allocated-bytes []
  (let [bean (java.lang.management.ManagementFactory/getThreadMXBean)]
    (when (and (instance? com.sun.management.ThreadMXBean bean)
               (.isThreadAllocatedMemorySupported ^com.sun.management.ThreadMXBean bean)
               (.isThreadAllocatedMemoryEnabled ^com.sun.management.ThreadMXBean bean))
      (let [n (.getTotalThreadAllocatedBytes ^com.sun.management.ThreadMXBean bean)]
        (when (>= n 0) n)))))

(defn trial [models {:keys [name args step] :as fixture} method budget rep]
  (let [app (apply a/application (models name) args)
        opts (merge {:seed [41 rep] :executor (execution/synchronous-executor)}
                    (case method
                      "rmh" {:method :rmh :iterations budget :burn (quot budget 4) :chains 4 :step-size step}
                      "population" {:method :tempered :proposal :independent :particles budget}
                      "filter" {:method :smc :particles budget}
                      "trace" {:method :tempered :particles budget}))
        {:keys [backend reasons]} (if (= method "filter")
                                    {:backend :trace}
                                    (infer/explain-inference app opts))
        base (assoc (dissoc fixture :args) :system "foerster" :method method :rep rep :budget budget
                    :backend backend :reasons (vec (distinct (map :reason reasons))))]
    (if (= :unsupported backend)
      (assoc base :status :unsupported)
      (let [before (allocated-bytes)
            t (System/nanoTime)
            p (harness/run-infer (+ 41 rep) #(infer/infer app opts))
            seconds (/ (- (System/nanoTime) t) 1e9)
            after (allocated-bytes)
            {:keys [mean sd draws rhat ess-bulk]} (diag/summary p identity)
            expected (if (= method "rmh") (* 4 (- budget (quot budget 4))) budget)]
        (when-not (and (= draws expected) (every? #(Double/isFinite (double %)) [mean sd]))
          (throw (ex-info "Invalid posterior" {:case name :draws draws :expected expected})))
        (cond-> (assoc base :seconds seconds :mean mean :sd sd :draws draws :status :ok)
          (and before after (>= after before)) (assoc :allocated_bytes (- after before))
          rhat (assoc :chains (diag/chains p identity)
                      :rhat (when (Double/isFinite rhat) rhat)
                      :ess (when (Double/isFinite ess-bulk) ess-bulk))
          (:temperatures p) (assoc :steps (dec (count (:temperatures p)))))))))

(defn run-panel [input output level method n repeats & names]
  (let [cases (filterv #(and (= level (:level %)) (or (empty? names) ((set names) (:name %))))
                       (comparison.ladder-inputs/read-cases input))
        budget (parse-long n)
        rounds (parse-long repeats)
        failures (atom [])]
    (when-not (and (seq cases) (every? (set (map :name cases)) names) (>= budget 8) (pos? rounds))
      (throw (ex-info "Invalid selection or budget" {:level level :names names})))
    (with-open [out (io/writer output)]
      (doseq [rep (range rounds) fixture cases]
        (println rep (:name fixture))
        (flush)
        (let [row (try (trial models fixture method budget rep)
                       (catch Exception e
                         (let [cause (last (take-while some? (iterate ex-cause e)))]
                           (swap! failures conj [(:name fixture) rep])
                           (.printStackTrace e)
                           (assoc (dissoc fixture :args) :system "foerster" :status :error
                                  :budget budget :rep rep :method method
                                  :error (str cause)))))]
          (.write out (str (json/write-str row) "\n"))
          (.flush out))))
    (when (seq @failures)
      (throw (ex-info "Some trials failed" {:failures @failures})))))

(defn -main [& args]
  (try (apply run-panel args)
       (finally (shutdown-agents))))
