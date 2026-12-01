(ns org.replikativ.foerster.steer-test
  "Steering a stochastic process by SMC against exact answers: five coin
  steps (randomness without a sample site, like a language model's output)
  tilted by exp(λ·heads). Twisting with the partial reward and plain
  best-of-N weighting reach the same exact posterior and evidence, with a
  barrier at every step."
  (:refer-clojure :exclude [await])
  (:require [clojure.test :refer [deftest is testing]]
            [org.replikativ.foerster.benchmark-test :as b]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.foerster.random :as random]
            [org.replikativ.foerster.inference.smc :as smc]
            [org.replikativ.foerster.inference.steer :as steer]
            [org.replikativ.spindel.core :as spindel :refer [task]]))

(def ^:private lambda 0.8)
(def ^:private steps 5)

(defn- coin-step
  "A 'model' step: a fair coin drawn outside any sample site."
  [heads]
  (task (+ heads (if (< (random/uniform01) 0.5) 1 0))))

(defn- process [twisted?]
  (steer/model (cond-> {:init 0
                        :step coin-step
                        :done? (constantly false)
                        :max-steps steps
                        :reward (fn [heads] (* lambda heads))}
                 twisted? (assoc :value (fn [heads] (* lambda heads))))))

;; heads ~ Binomial(5, ½) tilted by e^{λ·heads}: Binomial(5, e^λ/(1+e^λ)),
;; evidence ((1 + e^λ)/2)^5
(def ^:private p (/ (Math/exp lambda) (+ 1 (Math/exp lambda))))
(def ^:private exact-mean (* steps p))
(def ^:private exact-log-evidence (* steps (Math/log (/ (+ 1 (Math/exp lambda)) 2))))

(deftest twisted-and-untwisted-steering-agree-with-the-tilted-law
  (doseq [twisted? [true false]]
    (testing (if twisted? "twisted" "best-of-N")
      ;; the bounds are ~3 standard errors at 2000 particles; seed 41 of the
      ;; old engine's streams fell 3.8σ out on the world runtime's (ten other seeds:
      ;; mean error -0.02, none beyond 0.094)
      (let [measure (b/run-infer 46 #(smc/smc (fn [] (process twisted?)) 2000 {:resampling :stratified}))
            mean (b/w-mean identity (b/weighted-values measure))]
        (is (< (Math/abs (- mean exact-mean)) 0.1) (str mean " vs " exact-mean))
        (is (< (Math/abs (- (m/log-marginal measure) exact-log-evidence)) 0.05)
            (str (m/log-marginal measure) " vs " exact-log-evidence))
        (is (= (dec steps) (count (:history measure))) "a barrier at every step but the last")))))

(deftest the-trajectory-is-in-the-trace
  (let [measure (b/run-infer 42 #(smc/smc (fn [] (process true)) 20 {}))
        [particle] (first (m/get-particles measure))]
    (is (= (m/get-value particle) (m/site-value particle [:steer/state (dec steps)])))
    (is (every? #(some? (m/site-value particle [:steer/state %])) (range steps)))))

(defn- biased-step
  "The fair coin step proposed by a coin with heads 0.8, weighted back to ½."
  [heads]
  (task (if (< (random/uniform01) 0.8)
          (steer/weighted (inc heads) (Math/log (/ 0.5 0.8)))
          (steer/weighted heads (Math/log (/ 0.5 0.2))))))

(deftest a-weighted-proposal-keeps-the-target
  ;; the steps come from another coin; their weights restore the fair one
  (let [measure (b/run-infer 43 #(smc/smc (fn [] (steer/model {:init 0 :step biased-step :done? (constantly false)
                                                               :max-steps steps
                                                               :value (fn [heads] (* lambda heads))
                                                               :reward (fn [heads] (* lambda heads))}))
                                          2000 {:resampling :stratified}))
        mean (b/w-mean identity (b/weighted-values measure))
        [particle] (first (m/get-particles measure))]
    (is (< (Math/abs (- mean exact-mean)) 0.1) (str mean " vs " exact-mean))
    (is (< (Math/abs (- (m/log-marginal measure) exact-log-evidence)) 0.05)
        (str (m/log-marginal measure) " vs " exact-log-evidence))
    (is (= (* lambda (m/get-value particle)) (m/site-value particle :steer/reward)))))

(deftest a-seeded-run-repeats-however-the-particles-interleave
  ;; the coin is the process's own randomness, drawn outside any sample
  ;; site: it comes from the particle's world, not a generator the
  ;; particles share in arrival order
  (let [run #(b/run-infer 43 (fn [] (smc/smc (fn [] (process false)) 500 {:resampling :stratified})))
        values (fn [measure] (mapv first (b/weighted-values measure)))]
    (is (= (values (run)) (values (run)) (values (run))))))
