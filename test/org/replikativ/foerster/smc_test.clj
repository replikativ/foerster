(ns org.replikativ.foerster.smc-test
  "SMC's resampling schemes and its per-barrier history."
  (:require [clojure.test :refer [deftest is testing]]
            [is.simm.partial-cps.runtime :as runtime]
            [org.replikativ.foerster.benchmark-test :as b]
            [org.replikativ.foerster.core :as infer]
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

(deftest the-initial-population-starts-together
  ;; Under either world policy every particle's first site draws at once,
  ;; as after a barrier: a slow law (a model call, a tool) drawn by one
  ;; particle at a time held the launch for n draws. Each draw waits until
  ;; all n draws have started; the first to give up opens the latch for the
  ;; rest, so a launch one particle at a time fails in one timeout.
  (doseq [policy [:fresh :fork]]
    (testing (name policy)
      (let [n 4
            started (java.util.concurrent.CountDownLatch. n)
            timed-out (atom 0)
            law (dist/generative [:first] (fn []
                                            (.countDown started)
                                            (when-not (.await started 5 java.util.concurrent.TimeUnit/SECONDS)
                                              (swap! timed-out inc)
                                              (dotimes [_ n] (.countDown started)))
                                            (rand-nth [:a :b])))
            model (fn [] (task (let [x (sample law :id :x)]
                                 (observe (dist/flip (if (= :a x) 0.9 0.2)) true :id :y)
                                 x)))
            measure (b/run-infer 24 #(infer/smc-infer model n {:world-policy policy}))]
        (is (= n (count (m/get-particles measure))))
        (is (zero? @timed-out) "every first draw ran while the others did")))))

(deftest a-seeded-population-is-fixed-whatever-the-launch-order
  (let [model (fn [] (task (let [x (sample (dist/normal 0.0 1.0) :id :x)]
                             (observe (dist/normal x 1.0) 0.5 :id :y)
                             (sample (dist/normal x 1.0) :id :z))))
        values #(mapv (comp m/get-value first)
                      (m/get-particles (b/run-infer % (fn [] (infer/smc-infer model 16 {:seed 7})))))]
    (is (= (values 1) (values 2) (values 3)))))

(deftest an-ancestor-with-one-child-goes-on-in-its-own-world
  ;; A fork nobody else shares costs a world, and whatever the program holds
  ;; outside Spindel would have to be copied for it.
  (let [world #(System/identityHashCode (spindel/current-world))
        model (fn [likely?]
                (fn [] (task (let [x (sample (dist/uniform 0.0 1.0) :id :x)
                                   before (world)]
                               (observe (dist/flip (if (or likely? (< x 0.1)) 0.5 1e-9)) true :id :y)
                               [before (world)]))))
        run (fn [likely? & [opts]]
              (mapv (comp m/get-value first)
                    (m/get-particles (b/run-infer 3 #(smc/smc (model likely?) 40
                                                              (merge {:seed 1 :resample-threshold ##Inf} opts))))))]
    (testing "equal weights: everyone has one child"
      (is (every? (fn [[before after]] (= before after)) (run true))))
    (testing "few survive: their children run in worlds of their own"
      (let [worlds (run false)]
        (is (= 40 (count (set (map second worlds)))))
        (is (every? (fn [[before after]] (not= before after)) worlds))))
    (testing "methods that return to earlier states fork every child"
      (doseq [opts [{:retained {:x 0.05}} {:anchors :all}]]
        (is (every? (fn [[before after]] (not= before after)) (run true opts)) (str opts))))))
