(ns org.replikativ.foerster.seed-test
  "`:seed` fixes an iterated particle method's run, and its sweeps still
  draw afresh."
  (:require [clojure.test :refer [deftest is testing]]
            [org.replikativ.foerster.benchmark-test :as b]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.effects :refer [observe sample]]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.foerster.weights :as weights]
            [org.replikativ.spindel.core :as spindel :refer [task]]))

(defn- model []
  (task (let [x (sample (dist/normal 0.0 1.0) :id :x)]
          (observe (dist/normal x 1.0) 0.5 :id :y)
          x)))

(defn- values [opts process-seed]
  (mapv (comp m/get-value first)
        (m/get-particles (b/run-infer process-seed #(infer/infer (fn [] (model)) opts)))))

(deftest seeded-sweeps-draw-afresh
  (doseq [opts [{:method :pimh :particles 5 :iterations 4 :seed 99}
                {:method :pgibbs :particles 5 :iterations 4 :seed 99}
                {:method :ipmcmc :particles 5 :iterations 2 :num-nodes 4 :seed 99}]]
    (testing (name (:method opts))
      (let [vs (values opts 1)]
        (is (< (* 2 (count (distinct (take 5 vs)))) (count (distinct vs))) "the sweeps differ")
        (is (= vs (values opts 2)) ":seed fixes the run, whatever the process generator")))))

(deftest seeded-tempering-is-fixed
  (let [opts {:method :tempered :particles 8 :seed 99}
        vs (values opts 1)]
    (is (= vs (values opts 2)) ":seed fixes the run, whatever the process generator")
    (is (not= vs (values (assoc opts :seed 100) 1)) "another seed, another run")))

(deftest canonical-particle-seeds-preserve-the-world-runtime-baseline
  (let [model (fn []
                (task
                 (let [x (sample (dist/flip 0.3) :id :x)
                       y (sample (dist/flip (if x 0.8 0.2)) :id :y)]
                   (observe (dist/flip (if x 0.9 0.2)) true :id :obs-x)
                   (observe (dist/flip (if y 0.7 0.1)) true :id :obs-y)
                   [x y])))
        posterior (b/run-infer 1 #(infer/smc-infer model 40 {:seed 91 :world-policy :fork}))]
    (is (= {[false false] 17 [false true] 4 [true false] 1 [true true] 18}
           (frequencies (map m/get-value (m/get-contexts posterior)))))
    (is (= -1.1768441369376839 (m/log-marginal posterior)))))

(deftest impossible-and-empty-runs-say-so
  (testing "a population whose particles are all impossible has no posterior"
    (let [measure (b/run-infer 3 #(infer/infer (fn [] (task (let [x (sample (dist/normal 0.0 1.0) :id :x)]
                                                              (observe (dist/uniform 5.0 6.0) x :id :y)
                                                              x)))
                                               {:method :smc :particles 20}))]
      (is (= ##-Inf (m/log-marginal measure)))
      (is (thrown-with-msg? clojure.lang.ExceptionInfo #"probability zero"
                            (m/measure-stats measure identity)))))
  (testing "particle MCMC on a model that is impossible everywhere reports it"
    ;; conditional SMC resamples at every barrier, which must not make an
    ;; impossible population possible
    (doseq [wp [:fresh :fork]
            opts [{:method :pimh :particles 5 :iterations 3}
                  {:method :pgibbs :particles 5 :iterations 3}
                  {:method :pgas :particles 5 :iterations 3}
                  {:method :ipmcmc :particles 5 :iterations 2 :num-nodes 4}]]
      (testing [(:method opts) wp]
        (let [measure (b/run-infer 3 #(infer/infer (fn [] (task (let [x (sample (dist/normal 0.0 1.0) :id :x)]
                                                                  (observe (dist/uniform 5.0 6.0) x :id :y)
                                                                  x)))
                                                   (assoc opts :world-policy wp)))]
          (is (nil? (m/log-marginal measure)) "pooled chains do not estimate evidence")
          (is (every? #(= ##-Inf (second %)) (m/get-particles measure))
              "resampling must not give impossible particles positive weight")
          (is (thrown-with-msg? clojure.lang.ExceptionInfo #"probability zero"
                                (m/measure-stats measure m/get-value)))))))
  (testing "no particles, no measure"
    (is (thrown? Throwable (b/run-infer 4 #(infer/infer (fn [] (model)) {:method :smc :particles 0}))))
    (is (thrown? AssertionError (m/empirical [])))
    (is (thrown? clojure.lang.ExceptionInfo (weights/normalize-log-weights [0.0 ##NaN]))))
  (testing "infinite weights share the mass"
    (is (= [0.5 0.0 0.5] (weights/normalize-log-weights [##Inf 0.0 ##Inf])))))

(deftest a-burn-that-leaves-no-draws-is-refused
  (is (thrown-with-msg? Throwable #":burn leaves no draws"
                        (b/run-infer 5 #(infer/infer (fn [] (model)) {:method :mh :iterations 10 :burn 10})))))
