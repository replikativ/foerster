(ns org.replikativ.foerster.smc-test
  "SMC's resampling schemes and its per-barrier history."
  (:require [clojure.test :refer [deftest is testing]]
            [is.simm.partial-cps.runtime :as runtime]
            [org.replikativ.foerster.benchmark-test :as b]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.effects :refer [observe sample]]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.foerster.weights :as weights]
            [org.replikativ.foerster.inference.smc :as smc]
            [org.replikativ.foerster.runtime.execution :as ex]
            [org.replikativ.foerster.runtime.lifetime :as lt]
            [org.replikativ.spindel.core :as spindel :refer [task]]))

(deftest every-resampling-scheme-estimates-the-evidence
  (doseq [scheme [:systematic :stratified :residual :multinomial]]
    (testing (name scheme)
      (let [measure (b/run-infer 21 #(smc/smc (fn [] (b/conjugate-model)) 1000 {:resampling scheme
                                                                                :resample-threshold 1.0}))]
        (is (< (Math/abs (- (m/log-marginal measure) b/conjugate-log-evidence)) 0.2)
            (str (m/log-marginal measure) " vs " b/conjugate-log-evidence))))))

(deftest the-history-records-every-barrier
  (let [n 50
        measure (b/run-infer 22 #(smc/smc (fn [] (apply b/hmm-model b/hmm-args)) n
                                          {:resample-threshold 0.5 :genealogy? true}))
        history (:history measure)]
    (is (= 16 (count history)) "one entry per observation")
    (is (every? #(<= 1.0 (:ess %) n) history))
    (is (some :resampled? history))
    (is (every? (fn [{:keys [resampled? ancestors]}]
                  (if resampled?
                    (and (= n (count ancestors)) (every? #(< -1 % n) ancestors))
                    (nil? ancestors)))
                history))
    (testing "the evidence is the sum of the barriers' factors and the final mean weight"
      (let [final (weights/log-mean-exp (m/get-log-weights measure))
            factors (reduce + (keep :log-mean-weight history))]
        (is (< (Math/abs (- (m/log-marginal measure) (+ factors final))) 1e-9))))))

(deftest synchronous-driver-allows-an-asynchronous-world-handoff
  (let [driver (ex/synchronous-executor)
        w (lt/world {} {:executor driver :inline? false})
        caller (Thread/currentThread)]
    (try
      (let [ran-on (atom nil)]
        (.execute ^java.util.concurrent.Executor driver #(reset! ran-on (Thread/currentThread)))
        (is (identical? caller @ran-on))
        (is (not (identical? caller (spindel/host-call! w #(Thread/currentThread))))))
      (finally
        (spindel/release-world! w)
        (is (true? (spindel/await-complete w 5000 false)))))))

(deftest a-long-filter-on-the-synchronous-executor-completes
  ;; on an inline executor a thread losing a particle world's gate used to
  ;; reschedule its drainer inline, recursing until the stack overflowed and
  ;; stranding the world's work: the run waited forever (spindel H2)
  (let [ys (vec (take 150 (cycle [0.1 0.4 -0.2 0.3 0.0])))
        model (fn [] (task (loop [t 0 v (sample (dist/normal 0.0 1.0) :id [:v 0])]
                             (observe (dist/normal v 1.0) (nth ys t) :id [:y t])
                             (if (= t (dec (count ys)))
                               v
                               (recur (inc t) (sample (dist/normal v 0.1) :id [:v (inc t)]))))))
        measure (b/run-infer 23 #(smc/smc (fn [] (model)) 4 {:executor (ex/synchronous-executor)}))]
    (is (= 4 (count (m/get-particles measure))))
    (is (number? (m/log-marginal measure)))))

(deftest a-close-waiter-drives-the-result-continuation
  (let [finished (promise)]
    ((smc/smc #(task :ok) 1 {:seed [13 37]})
     (fn [_] (runtime/->thunk #(deliver finished :resumed)))
     #(deliver finished %))
    (is (= :resumed (deref finished 5000 ::timeout)))))
