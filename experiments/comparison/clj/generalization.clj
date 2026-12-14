(ns comparison.generalization
  "Small, seeded regression panel. See experiments/comparison/README.md."
  (:require [clojure.edn :as edn]
            [clojure.java.io :as io]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.benchmark-test :as harness]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.diagnostics :as diag]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [observe sample]]
            [org.replikativ.foerster.inference.compiled :as c]
            [org.replikativ.foerster.inference.compiled-tempering :as ct]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.foerster.runtime.execution :as execution]
            [org.replikativ.foerster.weights :as weights]))

(def regression
  (a/model [xs ys]
           (let [a (sample (d/normal 0.0 1.0) :id :a)
                 b (sample (d/normal 0.0 1.0) :id :b)]
             (loop [i 0]
               (when (< i (count xs))
                 (observe (d/normal (+ a (* b (nth xs i))) 1.0) (nth ys i) :id [:y i])
                 (recur (inc i))))
             b)))

(def logistic
  (a/model []
           (let [a (sample (d/normal 0.0 1.0) :id :a)
                 b (sample (d/normal 0.0 1.0) :id :b)]
             (observe (d/binomial-logit 30 (+ a b)) 22 :id :plus)
             (observe (d/binomial-logit 30 (- a b)) 12 :id :minus)
             b)))

(def counts
  (a/model [ys]
           (let [x (sample (d/normal 0.0 1.0) :id :x)
                 law (d/poisson (Math/exp x))]
             (loop [i 0]
               (when (< i (count ys))
                 (observe law (nth ys i) :id [:y i])
                 (recur (inc i))))
             x)))

(def hierarchical
  (a/model [ys]
           (let [mu (sample (d/normal 0.0 1.0) :id :mu)]
             (loop [i 0]
               (when (< i (count ys))
                 (let [x (sample (d/normal mu 1.0) :id [:x i])]
                   (observe (d/normal x 1.0) (nth ys i) :id [:y i])
                   (recur (inc i)))))
             mu)))

(def state-space
  (a/model [ys]
           (loop [i 0 prev 0.0]
             (if (< i (count ys))
               (let [x (sample (d/normal (* 0.8 prev) 1.0) :id [:x i])]
                 (observe (d/normal x 1.0) (nth ys i) :id [:y i])
                 (recur (inc i) x))
               prev))))

(def branching
  (a/model []
           (let [z (sample (d/flip 0.4) :id :z)]
             (if z
               (let [x (sample (d/normal 1.0 1.0) :id :extra)]
                 (observe (d/normal x 1.0) 0.6 :id :right)
                 1.0)
               (do (observe (d/normal -1.0 1.0) 0.6 :id :left) 0.0)))))

(defn- integrate [sd log-likelihood]
  (let [xs (mapv #(* 0.005 %) (range -2400 2401))
        prior (d/normal 0.0 sd)
        lw (mapv #(+ (d/logpdf prior %) (log-likelihood %)) xs)]
    [(reduce + (map * xs (weights/normalize lw)))
     (+ (Math/log 0.005) (weights/log-sum-exp lw))]))

(defn- kalman [ys]
  (loop [ys ys m 0.0 v 0.0 z 0.0]
    (if-let [y (first ys)]
      (let [pred (* 0.8 m) p (+ 1.0 (* 0.64 v)) k (/ p (inc p))]
        (recur (next ys) (+ pred (* k (- y pred))) k
               (+ z (d/logpdf (d/normal pred (Math/sqrt (inc p))) y))))
      [m z])))

(defn- panel []
  (let [xs (vec (take 24 (cycle [-1.0 1.0])))
        ys (mapv #(+ 0.2 (* 0.7 %)) xs)
        n (count xs)
        groups [-0.3 0.8 1.9]
        series [0.2 -0.6 0.5 1.3]
        events [3 1 4 2 5 2 4 3]
        ;; a+b and a-b are independent N(0,2) under the prior.
        group (fn [k] (integrate (Math/sqrt 2.0) #(d/logpdf (d/binomial-logit 30 %) k)))
        [plus zp] (group 22)
        [minus zm] (group 12)
        left (* 0.6 (Math/exp (d/logpdf (d/normal -1.0 1.0) 0.6)))
        right (* 0.4 (Math/exp (d/logpdf (d/normal 1.0 (Math/sqrt 2.0)) 0.6)))]
    [[:gaussian regression [xs ys]
      [(/ (* 0.7 n) (inc n))
       (* -0.5 (+ (* n (Math/log (* 2.0 Math/PI))) (* 2.0 (Math/log (inc n))) (/ (reduce + (map #(* % %) ys)) (inc n))))]]
     [:logistic logistic [] [(/ (- plus minus) 2.0) (+ zp zm)]]
     [:poisson counts [events]
      (integrate 1.0 (fn [x] (let [law (d/poisson (Math/exp x))] (reduce + (map #(d/logpdf law %) events)))))]
     [:hierarchical hierarchical [groups]
      (integrate 1.0 (fn [mu] (reduce + (map #(d/logpdf (d/normal mu (Math/sqrt 2.0)) %) groups))))]
     [:state-space state-space [series] (kalman series)]
     [:branching branching [] [(/ right (+ left right)) (Math/log (+ left right))]]]))

(defn- allocated []
  (try (.getTotalThreadAllocatedBytes (java.lang.management.ManagementFactory/getThreadMXBean))
       (catch Exception _ nil)))

(defn- measure [f]
  (let [before (allocated)
        start (System/nanoTime)
        r (f)
        elapsed (/ (- (System/nanoTime) start) 1e9)
        after (allocated)]
    [r (cond-> {:seconds elapsed}
         (and before after (<= 0 before after)) (assoc :allocated-bytes (- after before)))]))

(defn- trial [label model args [mean log-z] plan method rep]
  (let [seed [17 rep]
        common {:seed seed :executor (execution/synchronous-executor)}
        chain-opts (assoc common :chains 4 :iterations 5000 :burn 1000 :step-size 0.5)
        run (case method
              :trace #(infer/infer (fn [] (apply model args))
                                   {:method :tempered :particles 256 :seed seed})
              (:rmh :pointwise-rmh) #(c/rmh plan chain-opts)
              (:auto-rmh :explicit-rmh)
              #(infer/infer (apply a/application model args)
                            (cond-> (assoc chain-opts :method :rmh)
                              (= :explicit-rmh method) (assoc :execution :compiled)))
              #(ct/tempered plan 2000 (assoc common :proposal method)))
        [p timing] (measure #(harness/run-infer (+ 17 rep) run))
        summary (diag/summary p identity)
        row (merge timing {:model label :method method :rep rep :mean (:mean summary)
                           :mean-error (- (:mean summary) mean) :draws (:draws summary)}
                   (if (:chain-lengths p)
                     {:rhat (:rhat summary) :ess-bulk (:ess-bulk summary)
                      :mixing-warning? (or (> (:rhat summary) 1.01) (< (:ess-bulk summary) 400))
                      :ess-per-second (/ (:ess-bulk summary) (:seconds timing))}
                     {:distinct-values (diag/distinct-count p identity)
                      :log-z-error (- (m/log-marginal p) log-z)
                      :moves (get-in p [:rejuvenation :moves]) :steps (dec (count (:temperatures p)))}))]
    (when-not (and (every? #(Double/isFinite (double %)) (filter number? (vals row)))
                   (< (Math/abs (:mean-error row)) 0.35)
                   (< (Math/abs (get row :log-z-error 0.0)) 0.75))
      (throw (ex-info "Statistical smoke check failed" row)))
    [row (when (:chain-lengths p)
           (mapv (fn [particle]
                   [(m/get-value particle)
                    (into {} (for [addr (:addresses plan)]
                               [addr (m/site-value particle addr)]))])
                 (m/get-contexts p)))]))

(defn- compile-plans [label model args]
  (let [decision (infer/explain-inference (apply a/application model args) {:method :rmh})]
    (when-not (= (if (= label :branching) :trace :compiled) (:backend decision))
      (throw (ex-info "Unexpected RMH selection" {:label label :decision decision}))))
  (if (= label :branching)
    (try
      (apply c/compile-pointwise model args)
      (throw (ex-info "Dynamic structure was compiled" {}))
      (catch clojure.lang.ExceptionInfo e
        (when-not (and (= ::c/not-static (:type (ex-data e)))
                       (some #(= :value-dependent-structure (:reason %)) (:refusals (ex-data e))))
          (throw e))
        {:trace [nil nil]}))
    (let [pointwise (measure #(apply c/compile-pointwise model args))]
      {:rmh (measure #(apply c/compile-model model args))
       ;; Public paths pay for their own planning and compilation inside trial.
       :auto-rmh [(select-keys (first pointwise) [:addresses]) nil]
       :explicit-rmh [(select-keys (first pointwise) [:addresses]) nil]
       :pointwise-rmh pointwise :independent pointwise :random-walk pointwise})))

(defn- median [xs]
  (let [v (vec (sort xs)) n (count v)]
    (/ (+ (v (quot n 2)) (v (quot (dec n) 2))) 2.0)))

(defn summarize [file]
  (let [rows (with-open [in (io/reader file)] (mapv edn/read-string (line-seq in)))]
    (when-not (= (frequencies (map (juxt :model :method :rep) rows))
                 (into {} (for [[label] (panel)
                                method (if (= label :branching) [:trace]
                                           [:rmh :pointwise-rmh :auto-rmh :explicit-rmh :independent :random-walk])
                                rep (range 4)]
                            [[label method rep] 1])))
      (throw (ex-info "Missing or duplicate benchmark trials" {:path file})))
    (into (sorted-map)
          (for [[k runs] (group-by (juxt :model :method) (remove #(zero? (:rep %)) rows))]
            [k (merge
                (into {} (for [metric [:seconds :allocated-bytes :ess-per-second :moves :distinct-values]
                               :when (every? metric runs)]
                           [metric (median (map metric runs))]))
                (into {} (for [metric [:mean-error :log-z-error :rhat] :when (every? metric runs)]
                           [metric (apply max (map #(Math/abs (double (metric %))) runs))]))
                {:compile (get-in (first runs) [:compile :seconds])})]))))

(defn -main [path]
  (io/make-parents (io/file path))
  (with-open [out (io/writer path)]
    (doseq [[label model args truth] (panel)]
      (let [plans (compile-plans label model args)
            methods (vec (keys plans))]
        (doseq [rep (range 4)]
          (let [trials (mapv (fn [method]
                               (let [[plan timing] (plans method)
                                     [row draws] (trial label model args truth plan method rep)]
                                 [(assoc row :compile timing) draws]))
                             (take (count methods) (drop rep (cycle methods))))
                chains (into {} (for [[row draws] trials :when draws]
                                  [(:method row) draws]))]
            (when (and (not= label :branching)
                       (not (and (= #{:rmh :pointwise-rmh :auto-rmh :explicit-rmh} (set (keys chains)))
                                 (= 16000 (count (:rmh chains)))
                                 (apply = (vals chains)))))
              (throw (ex-info "RMH execution changed seeded draws" {:model label :rep rep})))
            (doseq [[row] trials]
              (.write out (str (pr-str row) "\n")))
            (.flush out)
            (println label rep))))))
  (doseq [[k row] (summarize path)] (prn k row)))
