(ns comparison.mixed-regions
  "Measure terminal replay across asynchronous and world-ownership boundaries."
  (:require [org.replikativ.foerster.analysis :as analysis]
            [org.replikativ.foerster.choice-compiler :as sites]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.effects :refer [observe sample]]
            [org.replikativ.foerster.measure :as measure]
            [org.replikativ.foerster.moves.kernel :as k]
            [org.replikativ.foerster.runtime.execution :as execution]
            [org.replikativ.foerster.runtime.region :as region]
            [org.replikativ.foerster.terminal-compiler :as terminal]
            [org.replikativ.spindel.core :as sp]
            [org.replikativ.spindel.savepoint :as savepoint])
  (:import [com.sun.management ThreadMXBean]
           [java.lang.management ManagementFactory]))

(sites/install!)
(def before
  '(sp/await (sp/task (sp/sleep 1)
                      (swap! counts update :prefix inc)
                      (double (reduce + (range 100000))))))
(def after '(sp/await (sp/task (sp/sleep 1) (swap! counts update :downstream inc) true)))
(def prior '(sample (dist/flip 0.5) :id :x :init false))
(def observations '(doseq [i (range 256)]
                     (observe (dist/normal 0.5 1.0) 0.25 :id [:y i])))
(def forms
  {:async-prefix `(analysis/model [~'counts] (let [~'prefix ~before ~'x ~prior] ~observations ~'x))
   :async-in-suffix `(analysis/model [~'counts] (let [~'prefix ~before ~'x ~prior] ~after ~observations ~'x))})

(defn- simulator-source [independent? steps]
  `(analysis/model [~'counts]
                   (let [~'start (sp/await (sp/task (sp/sleep 1) (swap! ~'counts update :prefix inc) 1.0))
                         ~'x ~prior
                         ~'rate (if ~'x 1.001 1.0)]
                     (letfn [(~'forecast [~'id ~'rate]
                               (sp/task
                                (let [~'out (loop [~'i 0 ~'position (double ~'start) ~'velocity 0.0]
                                              (if (< ~'i ~steps)
                                                (recur (inc ~'i)
                                                       (+ ~'position (* 0.03 ~'velocity))
                                                       (+ (* 0.999 ~'velocity) (* -0.03 ~'rate ~'position)))
                                                ~'position))]
                                  (observe (dist/normal ~'out 2.0) 0.0 :id ~'id)
                                  ~'out)))]
                       [(sp/await (~'forecast :control ~(if independent? 1.0 'rate)))
                        (sp/await (~'forecast :treatment ~'rate))]))))

(defn- compile-one [form mode]
  (if (= :baseline mode) (analysis/register-terminal-compiler! nil) (terminal/install!))
  (try (binding [terminal/*reuse-subcalls* (= :selective mode)] (eval form))
       (finally (analysis/register-terminal-compiler! nil))))
(def ^ThreadMXBean allocation-bean (ManagementFactory/getThreadMXBean))
(.setThreadAllocatedMemoryEnabled allocation-bean true)
(def moves 96)
(def kernel
  (k/involutive-kernel moves
                       {:propose (constantly {:aux nil :log-q 0.0})
                        :involution (fn [choices _] {:choices (update choices :x not) :aux nil :log-jacobian 0.0})
                        :log-q (constantly 0.0)}
                       {:samples :all :burn 8}))
(defn- trial [model executor world-policy]
  (let [prefix-counts (atom {:prefix 0 :downstream 0})
        world (sp/world {:executor executor})
        before (.getTotalThreadAllocatedBytes allocation-bean)
        start (System/nanoTime)]
    (try
      (let [result (sp/with-world world
                     (sp/value (infer/kernel-infer #(model prefix-counts) kernel 1
                                                   (cond-> {:seed 51 :world-policy world-policy}
                                                     (= :fresh world-policy) (assoc :executor executor)))
                               20000 nil))]
        (when-not result (throw (ex-info "Mixed benchmark timed out" {})))
        {:ns (- (System/nanoTime) start)
         :bytes (- (.getTotalThreadAllocatedBytes allocation-bean) before)
         :counts @prefix-counts
         :draws (mapv (juxt measure/get-value measure/get-trace) (measure/get-contexts result))})
      (finally (sp/release-world! world)
               (assert (sp/await-complete world 10000 false))))))
(defn- median [values]
  (let [xs (vec (sort values)) n (count xs)]
    (/ (+ (xs (quot (dec n) 2)) (xs (quot n 2))) 2.0)))
(defn- run-case [shape form executor world-policy modes detached? reused?]
  (let [models (binding [*ns* (the-ns 'comparison.mixed-regions)]
                 (into {} (map (fn [mode] [mode (compile-one form mode)])) modes))
        counts-expected {:prefix 1 :downstream (if (= shape :async-in-suffix) (inc moves) 0)}
        run! (fn [mode]
               (let [r (trial (models mode) executor world-policy)]
                 (assert (= counts-expected (:counts r)) [shape mode (:counts r)])
                 (assoc r :mode mode)))
        round (fn [i]
                (let [[head tail] (split-at (mod i (count modes)) modes)]
                  (mapv run! (concat tail head))))
        offer region/candidate
        fork savepoint/fork!
        coverage (into {}
                       (map (fn [mode]
                              (let [forks (atom 0) detached (atom 0) reused (atom 0)]
                                (with-redefs [savepoint/fork! (fn [& args] (swap! forks inc) (apply fork args))
                                              region/candidate (fn [& args]
                                                                 (when-let [outcome (apply offer args)]
                                                                   (swap! detached inc)
                                                                   (swap! reused + (region/reused-observations outcome))
                                                                   outcome))]
                                  (run! mode))
                                [mode {:forks @forks :detached @detached :reused-observations @reused}])))
                       modes)]
    (assert (= (if detached? moves 0) (get-in coverage [:compiler :detached])) [shape coverage])
    (when (contains? models :selective)
      (assert (= (if detached? moves 0) (get-in coverage [:selective :detached])) [shape coverage])
      (assert (= (if reused? moves 0) (get-in coverage [:selective :reused-observations])) [shape coverage]))
    (doseq [i (range (if (contains? models :selective) 6 2))]
      (round i))
    (let [samples (vec (mapcat round (range 9)))
          _ (assert (apply = (map :draws samples)) [shape world-policy])
          summary (into {} (map (fn [[mode trials]]
                                  [mode {:ms (/ (median (map :ns trials)) 1e6)
                                         :bytes (median (map :bytes trials))}]))
                        (group-by :mode samples))
          row {:case shape :world-policy world-policy :attempts moves :coverage coverage
               :fixed-seed-draws-equal true :counts counts-expected :summary summary
               :samples (mapv #(dissoc % :draws) samples)}]
      (prn (dissoc row :samples)) (flush) row)))
(defn -main [out & [selection]]
  (try
    (with-open [executor (execution/thread-pool-executor {:threads 1})]
      (let [ordinary [:baseline :compiler]
            simulator [:baseline :compiler :selective]
            rows (if (= "simulator" selection)
                   [(run-case :independent-short (simulator-source true 20) executor :fresh simulator true true)
                    (run-case :independent-long (simulator-source true 50000) executor :fresh simulator true true)
                    (run-case :coupled-long (simulator-source false 50000) executor :fresh simulator true false)]
                   [(run-case :async-prefix (:async-prefix forms) executor :fresh ordinary true false)
                    (run-case :async-in-suffix (:async-in-suffix forms) executor :fresh ordinary false false)
                    (run-case :async-prefix (:async-prefix forms) executor :fork ordinary false false)])]
        (spit out (str (pr-str rows) "\n"))))
    (finally (shutdown-agents))))
