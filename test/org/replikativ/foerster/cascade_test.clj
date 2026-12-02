(ns org.replikativ.foerster.cascade-test
  "The particle cascade against exact answers: the evidence of a conjugate
  model (with room to branch, and with a cap that collapses copies into
  multiplicities) and the HMM's marginals on a thread pool."
  (:require [clojure.test :refer [deftest is testing]]
            [org.replikativ.foerster.benchmark-test :as b]
            [org.replikativ.foerster.inference.cascade :as cascade]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.foerster.runtime.execution :as executor]))

(deftest the-cascade-estimates-the-evidence
  (doseq [[label opts] [["room to branch" {}] ["a tight cap" {:cap 300}]]]
    (testing label
      (let [measure (b/run-infer 71 #(cascade/cascade (fn [] (b/conjugate-model)) 300 opts))
            {:keys [peak]} (:cascade measure)]
        ;; over 8 runs per setting the log error stayed within ±0.25
        (is (< (Math/abs (- (m/log-marginal measure) b/conjugate-log-evidence)) 0.4)
            (str (m/log-marginal measure) " vs " b/conjugate-log-evidence))
        (is (<= peak (or (:cap opts) 1200)))))))

(deftest the-cascade-follows-the-hmm-on-a-thread-pool
  (let [exec (executor/thread-pool-executor {:threads 4})]
    (try
      ;; The seed fixes every draw, but the running means depend on the
      ;; order particles arrive in on the pool, which no seed fixes
      ;; (`foerster.inference.cascade`), so the error is a random variable
      ;; of that order. Measured over 100 runs each on this pool beside
      ;; eight busy threads: with 300 particles and a cap of 400 the RMS
      ;; error had mean 0.066, sd 0.018 and a heavy tail (max 0.155, 6 runs
      ;; above 0.1: collapses into multiplicities under a skewed arrival
      ;; order); with 600 and a cap of 800 (the same cap ratio) mean 0.045,
      ;; sd 0.010, max 0.080; with room to branch (400) over 40 runs mean
      ;; 0.053, sd 0.013, max 0.083. Each bound is about five standard
      ;; deviations above its mean.
      (doseq [[label n opts bound] [["room to branch" 400 {} 0.12] ["a little room" 600 {:cap 800} 0.1]]]
        (testing label
          (let [measure (b/run-infer 72 #(cascade/cascade (fn [] (apply b/hmm-model b/hmm-args)) n
                                                          (assoc opts :executor exec)))]
            (is (< (b/hmm-error (b/weighted-values measure)) bound))
            (is (<= (:peak (:cascade measure)) (or (:cap opts) 1600))))))
      (finally (.close ^java.lang.AutoCloseable exec)))))

(def ^:private hmm-log-evidence
  ;; the forward algorithm
  (let [[ys init trans obs] b/hmm-args
        p-init (mapv #(Math/exp (dist/logpdf init %)) (range 3))
        step (fn [alpha y]
               (mapv (fn [j]
                       (* (Math/exp (dist/logpdf (get obs j) y))
                          (reduce + (map (fn [i a] (* a (Math/exp (dist/logpdf (get trans i) j)))) (range 3) alpha))))
                     (range 3)))]
    (Math/log (reduce + (reduce step p-init ys)))))

(deftest collapsed-copies-keep-the-evidence
  ;; no room at all: most copies fold into multiplicities, and the evidence
  ;; must still come out right
  (let [measure (b/run-infer 73 #(cascade/cascade (fn [] (apply b/hmm-model b/hmm-args)) 400 {:cap 400}))
        {:keys [peak collapsed]} (:cascade measure)]
    (is (<= peak 400))
    (is (pos? collapsed))
    ;; arrival order is not seeded on the default executor: over 20 runs
    ;; the log evidence erred by −0.08 on average, sd 0.3, at most 0.56
    (is (< (Math/abs (- (m/log-marginal measure) hmm-log-evidence)) 0.9)
        (str (m/log-marginal measure) " vs " hmm-log-evidence))))
