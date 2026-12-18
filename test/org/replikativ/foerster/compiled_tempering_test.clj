(ns org.replikativ.foerster.compiled-tempering-test
  (:require [clojure.test :refer [deftest is]]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.benchmark-test :as b]
            [org.replikativ.foerster.contract :as contract]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [sample observe factor]]
            [org.replikativ.foerster.inference.compiled :as compiled]
            [org.replikativ.foerster.inference.compiled-tempering :as ct]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.foerster.moves.kernel :as k]
            [org.replikativ.foerster.random :as random]
            [org.replikativ.foerster.runtime.execution :as execution]
            [org.replikativ.foerster.runtime.lifetime :as lt]))

(def location
  (a/model [y]
           (let [x (sample (d/normal 0.0 1.0) :id :x)]
             (observe (d/normal x 1.0) y :id :y)
             (factor -0.5)
             x)))

(defn- posterior [opts]
  (b/run-infer 5 #(infer/infer (fn [] (location 2.0))
                               (merge {:method :tempered :compiled? true :particles 2000 :seed [1 2]} opts))))

(deftest posterior-evidence-and-traces
  (doseq [opts [{} {:proposal :random-walk :moves 3} {:waste-free 4 :moves 1}]]
    (let [p (posterior opts)
          xs (mapv m/get-value (m/get-contexts p))
          mean (/ (reduce + xs) (count xs))
          var (- (/ (reduce + (map #(* % %) xs)) (count xs)) (* mean mean))
          {:keys [moves accepted]} (:rejuvenation p)]
      (is (= 2000 (count xs)))
      (is (< (Math/abs (- 1.0 mean)) 0.08))
      (is (< (Math/abs (- 0.5 var)) 0.08))
      (is (< (Math/abs (- (m/log-marginal p) (- (d/logpdf (d/normal 0.0 (Math/sqrt 2.0)) 2.0) 0.5))) 0.12))
      (is (= :unverified (contract/normalizer-status p)))
      (is (= :population (get-in p [:inference-contract :adaptation])))
      (is (apply < (:temperatures p)))
      (is (= 1.0 (last (:temperatures p))))
      (is (<= 1 accepted moves))
      (when (:waste-free opts)
        (is (= (* 500 3 (dec (count (:temperatures p)))) moves)))
      (is (every? (fn [s]
                    (let [x (m/get-value s)]
                      (and (= x (m/site-value s :x))
                           (= (d/logpdf (d/normal x 1.0) 2.0) (get-in (m/get-trace s) [:y :log-prob])))))
                  (m/get-contexts p))))))

(deftest keyed-streams-and-move-counts
  (let [p (posterior {:particles 100})
        q (posterior {:particles 100 :executor (execution/synchronous-executor)})]
    (is (= p q))
    (is (= {:moves 0 :accepted 0} (:rejuvenation (posterior {:moves 0 :particles 100}))))))

(deftest proposal-density-ratio
  (let [mu [2.0 0.5 -0.2]
        law (d/mvn mu [[1.0 0.5 0.1] [0.5 1.0 0.2] [0.1 0.2 0.9]])
        l (object-array (map double-array (:chol law)))
        q #(#'ct/log-q (double-array %) (double-array mu) l (double-array 3))
        x [-2.0 0.8 0.2] y [0.1 2.0 2.0]]
    (is (< (Math/abs (- (- (q x) (q y)) (- (d/logpdf law x) (d/logpdf law y)))) 1e-12))))

(deftest refusal-and-cancellation
  (let [plan (compiled/compile-pointwise location 2.0)
        bounded (a/model [] (sample (d/beta 2.0 2.0) :id :x))
        l (lt/create)
        error (promise)]
    (doseq [opts [{:waste-free 10} {:waste-free 3} {:kernel :bogus} {:world-policy :fork} {:moves -1} {:proposal :unknown} {:ess-target 0.0} {:scale 1.0}]]
      (is (thrown? clojure.lang.ExceptionInfo (ct/tempered plan 10 opts))))
    (is (thrown? clojure.lang.ExceptionInfo (ct/tempered (compiled/compile-pointwise bounded) 10 {})))
    (is (thrown? clojure.lang.ExceptionInfo (infer/tempered-infer-op (fn [] (location 1.0)) 10
                                                                     {:compiled? true :world-policy :fork})))
    (lt/cancel! l)
    ((ct/tempered plan 10 (lt/with {:executor (execution/synchronous-executor)} l))
     #(deliver error :unexpected) #(deliver error %))
    (is (lt/stopping? (deref error 2000 nil)))))

(deftest implicit-seed-belongs-to-caller
  (let [plan (compiled/compile-pointwise location 2.0)
        pool (execution/thread-pool-executor {:threads 1})
        run (fn [executor]
              (let [result (promise)]
                (random/with-stream* 42 ::caller
                  #((ct/tempered plan 128 {:executor executor}) (partial deliver result) (partial deliver result)))
                (deref result 10000 :timeout)))]
    (try
      (let [p (run (execution/synchronous-executor))]
        (is (instance? org.replikativ.foerster.measure.EmpiricalMeasure p))
        (is (= p (run pool))))
      (finally (.shutdownNow ^java.util.concurrent.ExecutorService pool)))))

(deftest continuation-failure-is-not-a-second-settlement
  (let [plan (compiled/compile-pointwise location 2.0)
        rejected (atom 0)
        op (ct/tempered plan 100 {:executor (execution/synchronous-executor) :seed 7})]
    (is (thrown-with-msg? Exception #"continuation"
                          (op (fn [_] (throw (Exception. "continuation"))) (fn [_] (swap! rejected inc)))))
    (is (zero? @rejected))))

(deftest trace-kernels-remain-selectable
  (let [opts {:method :tempered :particles 32 :seed [7 8] :kernel (k/single-site-mh-kernel 2)}
        model (fn [] (location 1.0))
        p (b/run-infer 1 #(infer/infer model opts))]
    (is (= 32 (count (m/get-contexts p))))
    (is (pos? (get-in p [:rejuvenation :moves])))
    (is (thrown? clojure.lang.ExceptionInfo
                 (infer/infer-op model (assoc opts :compiled? true))))))

(deftest check-lifetime-during-population-creation
  (let [l (lt/create)
        plan (compiled/compile-pointwise location 2.0)
        calls (atom 0)
        cancel (fn []
                 (when (= 4 (swap! calls inc)) (lt/cancel! l))
                 ((:draw plan)))
        error (promise)]
    ((ct/tempered (assoc plan :draw cancel) 100 (lt/with {:executor (execution/synchronous-executor)} l))
     #(deliver error :unexpected) #(deliver error %))
    (is (lt/stopping? (deref error 2000 nil)))
    (is (= 4 @calls))))

(def bounded-location
  (a/model [] (sample (d/beta 2.0 2.0) :id :x)))

(deftest proposal-semantics-determine-which-capabilities-are-required
  (let [app (a/application location 2.0)
        opts {:method :tempered :particles 128 :seed [11 7] :moves 2}
        explain #(infer/explain-inference app (merge opts %))
        run (fn [more] (b/run-infer 3 #(infer/infer app (merge opts more))))]
    (is (= :trace (:backend (explain {}))))
    (is (= (run {}) (run {:execution :trace})))
    (doseq [proposal [:independent :random-walk]]
      (let [request {:proposal proposal}
            decision (explain request)]
        (is (= :compiled (:backend decision)))
        (is (= #{:draw :result :score! :real-line} (:requires decision)))
        (is (every? (:provides decision) (:requires decision)))
        (is (= (run request) (run (assoc request :compiled? true))))))
    (doseq [more [{:kernel (k/single-site-mh-kernel 1)} {:world-policy :fork} {:execution :trace}]]
      (is (= :unsupported (:backend (explain (assoc more :proposal :independent)))))
      (is (thrown? clojure.lang.ExceptionInfo (run (assoc more :proposal :independent)))))
    (let [bounded (a/application bounded-location)
          decision (infer/explain-inference bounded (assoc opts :proposal :independent))]
      (is (= :compiled (:backend (infer/explain-inference bounded {:method :rmh}))))
      (is (= :unsupported (:backend decision)))
      (is (= #{:real-line} (get-in decision [:reasons 0 :missing]))))))
