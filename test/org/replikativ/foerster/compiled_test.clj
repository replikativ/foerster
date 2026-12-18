(ns org.replikativ.foerster.compiled-test
  (:require [clojure.test :refer [deftest is]]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.benchmark-test :as b]
            [org.replikativ.foerster.inference.compiled :as c]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.diagnostics :as diag]
            [org.replikativ.foerster.diagnostics.arviz :as arviz]
            [org.replikativ.foerster.effects :refer [factor observe sample]]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.runtime.gfi :as gfi]
            [org.replikativ.foerster.runtime.choice :as choice]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.foerster.random :as random]
            [org.replikativ.foerster.runtime.execution :as sched]))

(def ^:private logistic
  (a/model [xs ns ys]
           (let [a (sample (dist/normal 0.0 1.0) :id :a)
                 b (sample (dist/normal 0.0 1.0) :id :b)]
             (loop [i 0]
               (when (< i (count xs))
                 (observe (dist/binomial (nth ns i) (/ 1.0 (+ 1.0 (Math/exp (- (+ a (* b (nth xs i))))))))
                          (nth ys i) :id [:putt i])
                 (recur (inc i))))
             {:a a :b b})))

(def ^:private data [[2.0 3.0 4.0 5.0] [100 90 80 70] [80 60 40 25]])

(deftest the-compiled-density-is-the-models-log-joint
  (let [{:keys [addresses log-density] :as scorer} (apply c/compile-density logistic data)
        full (apply c/compile-model logistic data)]
    (is (= #{:addresses :log-density} (set (keys scorer))))
    (is (= [:a :b] addresses (:addresses full)))
    (doseq [[av bv] [[0.3 -0.2] [1.1 -0.6] [-0.5 0.4]]]
      (let [{:keys [weight]} (b/run-infer 1 #(gfi/assess (fn [] (apply logistic data)) {:a av :b bv}))]
        (is (= (log-density (double-array [av bv])) ((:log-density full) (double-array [av bv]))))
        (is (< (Math/abs (- weight (log-density (double-array [av bv])))) 1e-9))))))

(def ^:private normal-mean
  (a/model [ys]
           (let [mu (sample (dist/normal 0.0 1.0) :id :mu)]
             (loop [i 0]
               (when (< i (count ys))
                 (observe (dist/normal mu 1.0) (nth ys i) :id [:y i])
                 (recur (inc i))))
             mu)))

(deftest rmh-on-the-compiled-density-finds-the-posterior
  (let [ys [0.8 1.4 0.3 1.9 1.1 0.6 1.5 0.9]
        exact (/ (reduce + ys) (inc (count ys)))
        measure (b/run-infer 2 #(c/rmh (c/compile-model normal-mean ys)
                                       {:iterations 20000 :burn 1000 :step-size 0.6 :chains 2}))
        mus (map m/get-value (m/get-contexts measure))]
    (is (= 38000 (count mus)) "every state after :burn, per chain")
    (is (= [19000 19000] (:chain-lengths measure)))
    (is (< (Math/abs (- exact (/ (reduce + mus) (count mus)))) 0.03))))

(deftest infer-rmh-compiled
  (let [ys [0.8 1.4 0.3 1.9 1.1 0.6 1.5 0.9]
        exact (/ (reduce + ys) (inc (count ys)))
        run #(b/run-infer 3 (fn [] (infer/infer (fn [] (normal-mean ys)) {:method :rmh :compiled? true :iterations 8000
                                                                          :burn 500 :chains 2 :step-size 0.6 :seed [1 2]})))
        measure (run)
        mus (map m/get-value (m/get-contexts measure))]
    (is (= [7500 7500] (:chain-lengths measure)))
    (is (< (Math/abs (- exact (/ (reduce + mus) (count mus)))) 0.05))
    (is (= mus (map m/get-value (m/get-contexts (run)))) "a seeded run repeats")
    (is (= (first mus) (m/site-value (first (m/get-contexts measure)) :mu)))))

(deftest a-model-whose-structure-depends-on-a-value-is-refused
  (let [mixture (a/model [y]
                         (let [z (sample (dist/flip 0.5) :id :z)]
                           (if z
                             (observe (dist/normal 1.0 1.0) y :id :a)
                             (observe (dist/normal -1.0 1.0) y :id :b))))]
    (is (= #{:value-dependent-structure :unknown-test :not-continuous}
           (set (map :reason (:refusals (ex-data (try (c/compile-model mixture 0.3)
                                                      (catch clojure.lang.ExceptionInfo e e))))))))))

(defn- counting-executor
  "An executor that runs its tasks on `inner`, counting them in `n`."
  [inner n]
  (reify java.util.concurrent.Executor
    (execute [_ r] (swap! n inc) (.execute ^java.util.concurrent.Executor inner r))))

(deftest compiled-chains-run-on-the-executor
  ;; no thread of their own: the chains are tasks of :executor, the same
  ;; draws whatever executes them
  (let [ys [0.8 1.4 0.3 1.9]
        run (fn [executor]
              (with-redefs [clojure.core/future-call (fn [_] (throw (ex-info "a chain on a future" {})))]
                (b/run-infer 4 (fn [] (infer/infer (fn [] (normal-mean ys)) {:method :rmh :compiled? true :iterations 300
                                                                             :chains 3 :step-size 0.6 :seed [3 4]
                                                                             :executor executor})))))
        tasks (atom 0)
        pool (sched/thread-pool-executor {:threads 2})]
    (try
      (let [pooled (run (counting-executor pool tasks))
            inline (run (sched/synchronous-executor))]
        (is (pos? @tasks))
        (is (= [300 300 300] (:chain-lengths pooled)))
        (is (= (map m/get-value (m/get-contexts pooled)) (map m/get-value (m/get-contexts inline)))))
      (finally (.close ^java.lang.AutoCloseable pool)))))

(deftest a-failing-chain-is-one-clean-error
  ;; one chain of eight throws: the run rejects once, with that error, never
  ;; resolves, and its own pool is not shut down under the other workers
  ;; (no RejectedExecutionException from them)
  (let [compiled (c/compile-model normal-mean [0.8 1.4])
        calls (atom 0)
        outcomes (atom [])
        with-stream* @#'random/with-stream*
        done (promise)]
    (with-redefs [random/with-stream* (fn [seed key f]
                                        (if (= 2 (swap! calls inc))
                                          (throw (ex-info "chain failed" {:type ::chain-failed}))
                                          (with-stream* seed key f)))]
      ((c/rmh compiled {:iterations 5 :chains 8 :seed [5 6]})
       #(do (swap! outcomes conj [:resolve %]) (deliver done true))
       #(do (swap! outcomes conj [:reject %]) (deliver done true)))
      (deref done 10000 nil)
      ;; let the other chains finish before looking
      (Thread/sleep 500))
    (is (= 1 (count @outcomes)) (str (mapv first @outcomes)))
    (is (= :reject (ffirst @outcomes)))
    (is (= ::chain-failed (:type (ex-data (second (first @outcomes))))))))

(def ^:private count-model
  (a/model [n k]
           (let [x (sample (dist/normal 0.0 1.0) :id :x)]
             (observe (dist/binomial n x) k :id :count)
             (observe (dist/binomial-logit n x) k :id :logit)
             (observe (dist/poisson (+ 1.0 x)) k :id :events)
             x)))

(defn- ordinary-count-score [n k x]
  (+ 0.0 (dist/logpdf (dist/normal 0.0 1.0) x)
     (dist/logpdf (dist/binomial n x) k)
     (dist/logpdf (dist/binomial-logit n x) k)
     (dist/logpdf (dist/poisson (+ 1.0 x)) k)))

(deftest fixed-counts-preserve-the-full-log-joint
  (doseq [[n k] [[0 0] [5 0] [5 5] [5.0 2.0] [7 3] [5 -1] [5 6] [5 0.5]]
          :let [score (:log-density (c/compile-density count-model n k))]
          x [0.0 0.3 1.0]]
    (is (= (ordinary-count-score n k x) (score (double-array [x]))) (str [n k x])))
  (let [score (:log-density (c/compile-model count-model 5 2))]
    (is (thrown? clojure.lang.ExceptionInfo (score (double-array [1.1]))))
    (with-redefs [dist/logpdf (constantly 2.0)]
      (is (= 8.0 (score (double-array [0.3])))))
    (with-redefs [dist/binomial (fn [_ _] (dist/poisson 3.0))]
      (is (= (ordinary-count-score 5 2 0.3) (score (double-array [0.3])))))))

(deftest preparation-belongs-to-one-model-instance
  (let [calls (atom 0)
        gamma dist/lgamma]
    (with-redefs [dist/lgamma (fn [x] (swap! calls inc) (gamma x))]
      (let [left (:log-density (c/compile-density count-model 11 3))
            right (:log-density (c/compile-density count-model 30 19))
            _ (left (double-array [0.3]))
            _ (right (double-array [0.3]))
            prepared @calls]
        (is (pos? prepared))
        (doseq [x [0.1 0.5 0.9]]
          (is (not= (left (double-array [x])) (right (double-array [x])))))
        (is (= prepared @calls))))))

(deftest unknown-counts-use-the-ordinary-density
  (let [model (a/model []
                       (let [x (sample (dist/normal 0.0 1.0) :id :x)]
                         (observe (dist/binomial (Math/abs (long x)) 0.5) 2 :id :y)
                         x))
        score (:log-density (c/compile-density model))]
    (doseq [x [-2.0 1.0 3.0 17.0 -2.0]]
      (is (= (+ (dist/logpdf (dist/normal 0.0 1.0) x)
                (dist/logpdf (dist/binomial (Math/abs (long x)) 0.5) 2))
             (score (double-array [x])))))))

(deftest preparation-preserves-seeded-moves
  (let [ordinary (with-redefs [choice/prepare-observation (constantly nil)]
                   (apply c/compile-model logistic data))
        prepared (apply c/compile-model logistic data)
        run (fn [model]
              (let [p (b/run-infer 2 #(c/rmh model {:iterations 100 :chains 2 :seed [17 19]}))]
                (mapv (juxt m/get-value m/get-trace) (m/get-contexts p))))]
    (is (= (run ordinary) (run prepared)))))

(deftest pointwise-scores-preserve-site-order-and-group-factors-with-data
  (let [model (a/model [k]
                       (let [x (sample (dist/normal 0.0 1.0) :id :x)]
                         (observe (dist/poisson (Math/exp x)) k :id :events)
                         (factor (- x) :id :weight)
                         (sample (dist/normal x 1.0) :id :y)))
        {:keys [score! sites addresses size result]} (c/compile-pointwise model 3)
        joint (:log-density (c/compile-density model 3))
        buffer (double-array size)]
    (is (= [:x :y] addresses))
    (is (= [:latent :observed :factor :latent] (mapv :kind sites)))
    (is (= [:x :events :y] (mapv :address (remove #(= :factor (:kind %)) sites))))
    (doseq [[a b] [[0.0 0.5] [-1.0 1.0] [0.3 0.2]]]
      (let [x (double-array [a b])
            px (dist/logpdf (dist/normal 0.0 1.0) a)
            py (dist/logpdf (dist/normal a 1.0) b)
            ll (dist/logpdf (dist/poisson (Math/exp a)) 3)]
        (is (identical? buffer (score! x buffer)))
        (is (= [(+ px py) (- ll a) px ll (- a) py] (vec buffer)))
        (is (= (joint x) (reduce + 0.0 (drop 2 buffer))))
        (is (= b (result x)))))
    (let [saved (vec buffer)]
      (is (thrown? clojure.lang.ExceptionInfo (score! buffer buffer)))
      (is (thrown? clojure.lang.ExceptionInfo (score! (double-array 1) buffer)))
      (is (thrown? clojure.lang.ExceptionInfo (score! (double-array 2) (double-array 2))))
      (is (= saved (vec buffer))))))

(deftest pointwise-scoring-reuses-static-eligibility
  (let [model (a/model []
                       (let [x (sample (dist/normal 0.0 1.0) :id :x)]
                         (when (pos? x) (observe (dist/normal x 1.0) 1.0 :id :y))
                         x))]
    (is (thrown? clojure.lang.ExceptionInfo (c/compile-pointwise model)))))

(deftest factors-score-the-entire-expression
  (let [model (a/model []
                       (let [x (sample (dist/normal 0.0 1.0) :id :x)]
                         (factor (dist/lgamma (+ 1.0 x)) :id :weight)
                         x))
        x (double-array [2.0])
        likelihood (dist/lgamma 3.0)
        {:keys [score! size]} (c/compile-pointwise model)
        scores (vec (score! x (double-array size)))]
    (is (= likelihood (scores 1) (scores 3)))
    (is (= (+ (dist/logpdf (dist/normal 0.0 1.0) 2.0) likelihood)
           ((:log-density (c/compile-density model)) x)))))

(deftest opaque-factors-are-refused
  (let [model (a/model [score]
                       (let [x (sample (dist/normal 0.0 1.0) :id :x)]
                         (factor (score x) :id :weight)
                         x))]
    (doseq [compile-model [c/compile-density c/compile-pointwise]]
      (is (= :unknown-factor
             (try (compile-model model inc)
                  (catch clojure.lang.ExceptionInfo e
                    (-> e ex-data :refusals first :reason))))))))

(defn- opaque-counts [n p] (dist/binomial n p))

(deftest preparation-follows-the-law-across-bindings
  (let [direct (a/model []
                        (let [x (sample (dist/normal 0.0 1.0) :id :x)]
                          (observe (dist/binomial 7 x) 3 :id :y)
                          (observe (dist/binomial-logit 8 x) 4 :id :z)
                          x))
        local (a/model []
                       (let [x (sample (dist/normal 0.0 1.0) :id :x)
                             counts (dist/binomial 7 x)
                             odds (dist/binomial-logit 8 x)]
                         (observe counts 3 :id :y)
                         (observe odds 4 :id :z)
                         x))
        opaque (a/model []
                        (let [x (sample (dist/normal 0.0 1.0) :id :x)]
                          (observe (opaque-counts 7 x) 3 :id :y)
                          x))
        score (fn [model]
                (let [{:keys [score! size]} (c/compile-pointwise model)
                      run #(vec (score! (double-array [%]) (double-array size)))]
                  (run 0.2)
                  (with-redefs [dist/lgamma (fn [_] (throw (Exception. "repeated normalization")))]
                    (mapv run [0.0 0.3 1.0]))))]
    (is (= (score direct) (score local)))
    (is (thrown? clojure.lang.ExceptionInfo (c/compile-pointwise opaque)))))

(defrecord OffsetLaw [offset calls]
  dist/Distribution
  (-draw [_] offset)
  (-logpdf [_ k] (- k offset))
  dist/PreparedObservation
  (-prepare-observation [_ k]
    (swap! calls inc)
    (fn [current] (- k (:offset current)))))

(deftest externally-prepared-and-ordinary-laws-compose
  (let [model (a/model [prior custom ordinary]
                       (let [x (sample prior :id :x)]
                         (observe custom 7 :id :a)
                         (observe ordinary 2 :id :b)
                         (observe (dist/poisson (Math/exp x)) 1 :id :c)
                         x))
        prior (dist/normal 0.0 1.0)
        calls (atom 0)
        custom (->OffsetLaw 3 calls)
        ordinary (reify dist/Distribution
                   (-draw [_] 0)
                   (-logpdf [_ k] (- k)))
        {:keys [score! size]} (c/compile-pointwise model prior custom ordinary)]
    (is (zero? @calls))
    (doseq [x [-1.0 0.0 1.0]]
      (let [scores (vec (score! (double-array [x]) (double-array size)))]
        (is (= [(dist/logpdf prior x) 4.0 -2.0 (dist/logpdf (dist/poisson (Math/exp x)) 1)]
               (subvec scores 2)))))
    (is (= 1 @calls))
    (is (thrown? clojure.lang.ExceptionInfo (c/compile-model model (dist/flip 0.5) custom ordinary)))
    (let [score (choice/prepare-observation 7)]
      (doseq [law [custom (->OffsetLaw 2 calls) ordinary (dist/poisson 2.0) custom]]
        (is (= (dist/logpdf law 7) (score law)))))))

(deftest large-plates-carry-the-running-score-in-model-order
  (let [ys (vec (take 1000 (cycle [1.0 1e8 0.5 -1.0])))
        joint (:log-density (c/compile-density normal-mean ys))
        {:keys [size score!]} (c/compile-pointwise normal-mean ys)
        out (double-array size)]
    (doseq [mu [0.2 -0.1]]
      (let [x (double-array [mu])
            prior (dist/logpdf (dist/normal 0.0 1.0) mu)
            scores (mapv #(dist/logpdf (dist/normal mu 1.0) %) ys)]
        (is (= (reduce + prior scores) (joint x)))
        (is (= (into [prior (reduce + 0.0 scores) prior] scores)
               (vec (score! x out))))))))

(deftest a-factor-cannot-introduce-untracked-randomness
  (let [draw (a/model [law]
                      (let [x (sample (dist/normal 0.0 1.0) :id :x)]
                        (factor (dist/draw law) :id :weight)
                        x))
        random-math (a/model [law]
                             (let [x (sample law :id :x)]
                               (factor (+ x (Math/random)) :id :weight)
                               x))]
    (doseq [model [draw random-math]
            compile-model [c/compile-density c/compile-pointwise]]
      (is (= :unknown-factor
             (try (compile-model model (dist/normal 0.0 1.0))
                  (catch clojure.lang.ExceptionInfo e
                    (-> e ex-data :refusals first :reason))))))))

(deftest literal-false-is-an-observation
  (let [model (a/model []
                       (let [x (sample (dist/beta 2 2) :id :x)]
                         (observe (dist/flip x) false :id :y)
                         x))
        {:keys [score! size]} (c/compile-pointwise model)]
    (is (= (Math/log 0.7) (aget ^doubles (score! (double-array [0.3]) (double-array size)) 1)))))

(deftest user-data-cannot-be-mistaken-for-a-latent-read
  (let [model (a/model []
                       (let [x (sample (dist/normal 0.0 1.0) :id :x)]
                         (observe (dist/categorical {{:site 0} 1 :other 2}) {:site 0} :id :y)
                         [x {:site 0}]))
        x (double-array [0.4])
        {:keys [score! size result]} (c/compile-pointwise model)]
    (is (= [0.4 {:site 0}] (result x)))
    (is (= (dist/logpdf (dist/categorical {{:site 0} 1 :other 2}) {:site 0})
           (aget ^doubles (score! x (double-array size)) 1)))))

(deftest explicit-addresses-must-be-unique
  (let [model (a/model []
                       (let [x (sample (dist/normal 0.0 1.0) :id :x)]
                         (observe (dist/normal x 1.0) 1.0 :id :y)
                         (observe (dist/normal x 1.0) 2.0 :id :y)
                         x))]
    (is (= :duplicate-address
           (try (c/compile-pointwise model)
                (catch clojure.lang.ExceptionInfo e
                  (-> e ex-data :refusals first :reason)))))))

(deftest a-symbolic-loop-is-not-a-single-execution
  (let [model (a/model [n]
                       (let [x (sample (dist/normal 0.0 1.0) :id :x)]
                         (loop [i 0]
                           (observe (dist/normal x 1.0) 1.0)
                           (when (< i (dec n)) (recur (inc i))))
                         x))]
    (is (= 5 (:size (c/compile-pointwise model 2))))
    (with-redefs [a/unroll-budget 2]
      (doseq [compile-model [c/compile-density c/compile-pointwise]]
        (is (= :unresolved-loop
               (try (compile-model model 4)
                    (catch clojure.lang.ExceptionInfo e
                      (-> e ex-data :refusals first :reason)))))))))

(deftest concurrent-first-use-with-changing-trial-counts
  (let [model (a/model []
                       (let [x (sample (dist/normal 0.0 1.0) :id :x)]
                         (observe (dist/binomial-logit (long x) x) 2 :id :y)
                         x))
        {:keys [score! size]} (c/compile-pointwise model)
        gate (java.util.concurrent.CyclicBarrier. 4)
        workers (mapv (fn [i]
                        (future
                          (let [out (double-array size)]
                            (.await gate 10 java.util.concurrent.TimeUnit/SECONDS)
                            (every? (fn [j]
                                      (let [x (double (inc (mod (+ 1 i j) 7)))]
                                        (= (dist/logpdf (dist/binomial-logit (long x) x) 2)
                                           (aget ^doubles (score! (double-array [x]) out) 3))))
                                    (range 100)))))
                      (range 4))]
    (is (= [true true true true] (mapv deref workers)))))

(deftest supplied-laws-honor-the-runtime-choice-options
  (let [model (a/model [law]
                       (let [x (sample (dist/normal 0 1) :id :x)]
                         (sample law :observe 2.0 :id :y)
                         (factor x :id :y)
                         x))
        law (dist/normal 0 1)
        {:keys [addresses sites size score!]} (c/compile-pointwise model law)]
    (is (= [:x] addresses))
    (is (= [:latent :observed :factor] (mapv :kind sites)))
    (is (= (+ (dist/logpdf law 2.0) 0.5)
           (aget ^doubles (score! (double-array [0.5]) (double-array size)) 1)))))

(deftest law-constructors-cannot-be-arbitrary-distribution-operations
  (let [model (a/model [mixture]
                       (let [x (sample (dist/normal 0 1) :id :x)]
                         (observe (dist/draw mixture) 0.0 :id :y)
                         x))
        mixture (dist/categorical {(dist/normal 0 1) 1 (dist/normal 3 1) 1})]
    (is (= :unknown-distribution
           (try (c/compile-pointwise model mixture)
                (catch clojure.lang.ExceptionInfo e
                  (-> e ex-data :refusals first :reason)))))))

(deftest pointwise-rmh-retains-the-accepted-observations
  (let [model (a/model [k]
                       (let [x (sample (dist/normal 0.0 1.0) :id :x)]
                         (observe (dist/binomial-logit 10 x) k :id :count)
                         (factor (* -0.5 x x) :id :penalty)
                         (observe (dist/normal x 1.0) 1.0 :id :reading)
                         x))
        run (fn [plan]
              (b/run-infer 2 #(c/rmh plan {:iterations 400 :burn 50 :chains 2
                                           :step-size 1.5 :seed [17 19]})))
        scalar (run (c/compile-model model 7))
        pointwise (run (c/compile-pointwise model 7))
        values #(mapv m/get-value (m/get-contexts %))
        draws (values pointwise)]
    (is (= [350 350] (:chain-lengths pointwise)))
    (is (= (values scalar) draws))
    (is (< 1 (count (distinct draws)) (count draws)))
    (is (every? empty? (diag/pointwise-log-likelihood scalar)))
    (is (= (mapv (fn [x] {:count (dist/logpdf (dist/binomial-logit 10 x) 7)
                          :reading (dist/logpdf (dist/normal x 1.0) 1.0)}) draws)
           (diag/pointwise-log-likelihood pointwise)))
    (doseq [diagnostic [diag/loo diag/waic]]
      (is (= #{:count :reading} (set (keys (:pointwise (diagnostic pointwise)))))))))

(deftest pointwise-rmh-refuses-ambiguous-traces
  ;; Unrolled structural addresses label source locations rather than
  ;; unique observations. A map would silently lose one of the two.
  (let [model (a/model []
                       (let [x (sample (dist/normal 0.0 1.0) :id :x)]
                         (loop [i 0]
                           (when (< i 2)
                             (observe (dist/normal x 1.0) 0.0)
                             (recur (inc i))))
                         x))
        plan (c/compile-pointwise model)
        error (promise)]
    ((c/rmh plan {:iterations 2}) #(deliver error :unexpected) #(deliver error %))
    (is (= ::c/duplicate-address (:type (ex-data (deref error 2000 nil)))))))

(deftest pointwise-output-through-infer
  (let [run (fn [retain?]
              (b/run-infer 3 #(infer/infer (fn [] (normal-mean [0.3 1.5]))
                                           {:method :rmh :compiled? true :pointwise? retain?
                                            :iterations 50 :chains 2 :seed [1 2]})))
        plain (run false)
        scored (run true)]
    (is (= (mapv m/get-value (m/get-contexts plain)) (mapv m/get-value (m/get-contexts scored))))
    (is (= #{[:y 0] [:y 1]} (set (keys (first (diag/pointwise-log-likelihood scored))))))
    (is (every? empty? (diag/pointwise-log-likelihood plain)))
    (doseq [diagnostic [diag/loo diag/waic]]
      (is (thrown-with-msg? clojure.lang.ExceptionInfo #":pointwise\? true" (diagnostic plain))))))

(deftest diagnostics-require-the-same-observations-in-every-draw
  (let [draw (fn [address]
               [(m/sample-particle nil {address {:observed? true :log-prob -1.0}}) 0.0])
        empty-draw [(m/sample-particle nil {}) 0.0]]
    (doseq [diagnostic [diag/loo diag/waic]
            draws [[empty-draw (draw :a)] [(draw :a) empty-draw] [(draw :a) (draw :b)]]]
      (is (= ::diag/inconsistent-pointwise-scores
             (try (diagnostic (m/markov-measure draws))
                  (catch clojure.lang.ExceptionInfo e (:type (ex-data e)))))))))

(deftest rmh-needs-a-coordinate-to-move
  (let [model (a/model [] (observe (dist/normal 0.0 1.0) 0.0 :id :y) 1)]
    (doseq [compile-model [c/compile-model c/compile-pointwise]]
      (let [error (promise)]
        ((c/rmh (compile-model model) {:iterations 1})
         #(deliver error :unexpected) #(deliver error %))
        (is (= ::c/no-latents (:type (ex-data (deref error 2000 nil)))))))))

(deftest applications-are-inspectable-without-running-a-factory
  (let [ys [1.0 2.0]
        app (a/application normal-mean ys)
        calls (atom 0)
        opaque (with-meta #(do (swap! calls inc) (normal-mean ys)) (meta normal-mean))]
    (is (= [normal-mean [ys]] (a/application-parts app)))
    (is (nil? (a/application-parts opaque)))
    (is (thrown? clojure.lang.ExceptionInfo (a/application opaque ys)))
    (is (thrown? clojure.lang.ExceptionInfo (a/application normal-mean)))
    (is (zero? @calls))
    (doseq [compiled? [false true]]
      (with-redefs [a/applied (fn [_] (throw (ex-info "Unexpected probe" {})))]
        (let [p (b/run-infer 3 #(infer/infer app {:method :rmh :compiled? compiled?
                                                  :iterations 8 :chains 2 :seed [1 2]}))]
          (is (= [8 8] (:chain-lengths p))))))))

(deftest variadic-applications-are-trace-only
  (let [model (a/model [x & xs] (sample (dist/normal x 1.0) :id :z) (count xs))
        app (a/application model 1.0 2.0 3.0)]
    (is (thrown? clojure.lang.ExceptionInfo (a/application model)))
    (is (thrown? clojure.lang.ExceptionInfo (c/compile-model model 1.0 2.0 3.0)))
    (is (= 2 (m/get-value (first (m/get-contexts
                                  (b/run-infer 7 #(infer/infer app {:method :rmh :iterations 2 :chains 1})))))))))

(def ^:private planner-calls (atom 0))

(def ^:private effectful
  (a/model []
           (swap! planner-calls inc)
           (sample (dist/normal 0.0 1.0) :id :x)))

(def ^:private initialized
  (a/model [] (sample (dist/normal 0.0 1.0) :id :x :init 1.0)))

(def ^:private branching
  (a/model []
           (if (sample (dist/flip 0.5) :id :z)
             (sample (dist/normal 0.0 1.0) :id :x)
             0.0)))

(deftest automatic-rmh-planning
  (let [app (a/application normal-mean [0.1 0.2])
        opts {:method :rmh :seed [7 4] :iterations 50 :chains 2}
        explain #(infer/explain-inference % opts)
        run (fn [extra] (b/run-infer 3 #(infer/infer app (merge opts extra))))
        calls (atom 0)]
    (is (= {:backend :compiled :dimension 1 :observations 2}
           (select-keys (explain app) [:backend :dimension :observations])))
    (is (= #{:draw :result :log-density :diagnostics} (:requires (explain app))))
    (is (= :compiled (:backend (explain (apply a/application logistic data)))))
    (is (= :trace (:backend (infer/explain-inference app (assoc opts :world-policy :fork)))))
    (is (= :trace (:backend (infer/explain-inference app (assoc opts :execution :trace)))))
    (is (= :trace (:backend (explain #(swap! calls inc)))))
    (is (= :trace (:backend (explain (a/application normal-mean (lazy-seq (swap! calls inc) [1.0]))))))
    (is (zero? @calls))
    (reset! planner-calls 0)
    (doseq [model [effectful branching initialized]]
      (is (= :trace (:backend (explain (a/application model))))))
    (is (zero? @planner-calls))
    (is (thrown? clojure.lang.ExceptionInfo (run {:compiled? true :execution :trace})))
    (is (thrown? clojure.lang.ExceptionInfo (run {:execution :unknown})))
    (is (thrown? clojure.lang.ExceptionInfo (run {:unknown-option true})))
    (is (= (mapv m/get-value (m/get-contexts (run {:execution :compiled})))
           (mapv m/get-value (m/get-contexts (run {})))))
    (is (= [50 50] (:chain-lengths (run {:execution :trace}))))))

(def ^:private factor-options
  (a/model []
           (let [x (sample (dist/normal 0.0 1.0) :id :x)]
             (factor (- x) :id (swap! planner-calls inc))
             x)))

(deftest planning-preserves-site-options-and-validates-chain-sizes
  (let [app (a/application normal-mean [0.0])]
    (reset! planner-calls 0)
    (is (= :trace (:backend (infer/explain-inference (a/application factor-options) {:method :rmh}))))
    (is (zero? @planner-calls))
    (doseq [backend [:auto :compiled :trace]
            bad [{:iterations -1} {:chains 0} {:burn 10} {:step-size 0.0}]]
      (is (thrown? clojure.lang.ExceptionInfo
                   (infer/infer-op app (merge {:method :rmh :iterations 10 :execution backend} bad)))))))

(def ^:private impossible-initial
  (a/model []
           (let [x (sample (dist/normal 0.0 1.0) :id :x)]
             (observe (dist/flip 0.0) true :id :bad)
             x)))

(deftest compiled-walks-reject-impossible-initial-states
  (doseq [mode [:auto :compiled :trace]]
    (let [error (try (b/run-infer 11 #(infer/infer-op (a/application impossible-initial)
                                                      {:method :rmh :execution mode :iterations 2 :chains 1}))
                     (catch clojure.lang.ExceptionInfo e e))]
      ;; on-savepoints wraps failures from numeric operations.
      (is (= ::infer/impossible-initial-state
             (:type (ex-data (if (= ::infer/inference-failed (:type (ex-data error)))
                               (ex-cause error) error))))))))

(deftest direct-numeric-walks-validate-before-drawing
  (let [error (promise)]
    ((c/rmh {} {:iterations -1}) #(deliver error :unexpected) #(deliver error %))
    (is (= ::infer/invalid-rmh-options (:type (ex-data (deref error 1000 nil)))))))

(def ^:private diagnostic-model
  (a/model [ys]
           (let [mu (sample (dist/normal 0.0 1.0) :id :mu)]
             (observe (dist/normal mu 1.0) (first ys) :id :a)
             (factor (* -0.1 mu mu))
             (let [x (sample (dist/normal mu 1.0) :id :x)]
               (observe (dist/normal x 1.0) (second ys) :id :b)
               x))))

(deftest on-demand-observations-match-retained-scores
  (let [app (a/application diagnostic-model [0.2 0.7])
        run (fn [overrides]
              (b/run-infer 5 #(infer/infer app (merge {:method :rmh :iterations 200 :burn 40
                                                       :chains 2 :seed [9 7]} overrides))))
        p (run {})
        eager (run {:pointwise? true})
        plain (run {:pointwise? false})
        expected (diag/pointwise-log-likelihood eager)]
    (is (= :compiled (:backend (infer/explain-inference app {:method :rmh}))))
    (is (= (:particles plain) (:particles p)))
    (is (= #{:mu :x} (set (keys (m/get-trace (first (m/get-contexts p)))))))
    (is (= #{:a :b} (set (keys (first expected)))))
    (is (= expected (diag/pointwise-log-likelihood p)))
    (is (= (arviz/inference-data eager) (arviz/inference-data p)))
    (is (= (diag/waic eager) (diag/waic p)))
    (is (= (diag/loo eager) (diag/loo p)))
    (is (every? empty? (diag/pointwise-log-likelihood plain)))
    (is (every? empty? (diag/pointwise-log-likelihood (update p :particles pop))))
    (let [requests (repeatedly 3 #(future (diag/pointwise-log-likelihood p)))]
      (is (every? #(= expected (deref % 10000 nil)) (doall requests))))))

(deftest indexed-plates-project-a-known-slot
  (let [model (a/model [groups ids]
                       (let [xs (loop [i 0 acc []]
                                  (if (< i groups)
                                    (recur (inc i) (conj acc (sample (dist/normal 0.0 1.0) :id [:x i])))
                                    acc))]
                         (loop [j 0]
                           (when (< j (count ids))
                             (observe (dist/normal (nth xs (nth ids j)) 0.5) 0.2 :id [:y j])
                             (recur (inc j))))
                         (nth xs 3)))
        ids (vec (take 257 (cycle [31 0 13 7])))
        graph (c/automatic-graph model [32 ids])
        {:keys [score! size result]} (c/compile-graph model [32 ids] :pointwise graph)
        joint (:log-density (c/compile-graph model [32 ids] :deferred graph))
        x (double-array (map #(/ % 10.0) (range 32)))
        terms (concat (map #(dist/logpdf (dist/normal 0.0 1.0) %) x)
                      (map #(dist/logpdf (dist/normal (aget x %) 0.5) 0.2) ids))]
    (is (= (mapv hash-set ids) (mapv #(get-in graph [:sites (+ 32 %) :reads]) (range (count ids)))))
    (is (= (aget x 3) (result x)))
    (is (= (reduce + 0.0 terms) (joint x)))
    (is (= terms (drop 2 (score! x (double-array size)))))))

(deftest vector-projection-preserves-strict-evaluation
  (let [strict (a/model []
                        (let [x (sample (dist/normal 0.0 1.0) :id :x)]
                          (nth [x (nth [1.0] (int x))] 0)))
        lookup (a/model [i]
                        (let [x (sample (dist/normal 0.0 1.0) :id :x)]
                          (nth (conj (vector x) 2.0) i)))
        x (double-array [3.0])]
    (is (thrown? IndexOutOfBoundsException ((:result (c/compile-model strict)) x)))
    (is (thrown? IndexOutOfBoundsException ((:result (c/compile-model lookup 2)) x)))
    (is (= 3.0 ((:result (c/compile-model lookup 0)) x)))
    (is (= 2.0 ((:result (c/compile-model lookup 1)) x)))))

(deftest projection-preserves-literal-checks-and-false-values
  (let [collisions (a/model [as-map]
                            (let [x (sample (dist/normal 0 1) :id :x)]
                              (if as-map {x :a (nth [x] 0) :b} #{x (nth [x] 0)})))]
    (doseq [as-map [true false]]
      (is (= :trace (:backend (infer/explain-inference (a/application collisions as-map) {:method :rmh}))))
      (is (thrown? clojure.lang.ExceptionInfo (c/compile-model collisions as-map)))))
  (let [model (a/model []
                       (let [x (sample (dist/normal 0 1) :id :x)
                             flag (nth (vector x false) 1)]
                         [x flag (if (pos? x) flag true) {:flag flag}]))
        result (:result (c/compile-model model))]
    (is (= [3.0 false false {:flag false}] (result (double-array [3.0]))))
    (is (= [-3.0 false true {:flag false}] (result (double-array [-3.0]))))))

(deftest projection-does-not-hide-strict-evaluation
  (let [model (a/model [kind]
                       (let [x (sample (dist/normal 0 1) :id :x)]
                         (if (= kind :map)
                           {nil :n false :a (nth [x false] 1) :b}
                           (if (= kind :set)
                             #{nil false (nth [x false] 1)}
                             (if (= kind :do)
                               (nth [x (do (nth [1] (int x)) false)] 0)
                               (nth [x (let [_ (nth [1] (int x))] false)] 0))))))]
    (doseq [kind [:map :set :do :let]]
      (is (= :trace (:backend (infer/explain-inference (a/application model kind) {:method :rmh}))) (str kind))
      (is (thrown? clojure.lang.ExceptionInfo (c/compile-model model kind)) (str kind)))))

(defn- check-explicit-refusal [model reason]
  (doseq [compile-fn [c/compile-model c/compile-density c/compile-pointwise]]
    (let [error (try (compile-fn model) nil (catch clojure.lang.ExceptionInfo e e))]
      (is (= ::c/not-static (:type (ex-data error))))
      (is (= [{:reason reason}] (:refusals (ex-data error)))))))

(deftest explicit-compilers-translate-analysis-refusals
  (let [model (a/model []
                       (let [x (sample (dist/normal 0 1) :id :x)]
                         (nth [1] (int x))
                         x))]
    (check-explicit-refusal model :discarded-expression)
    (is (= :discarded-expression (-> (infer/explain-inference (a/application model) {:method :rmh})
                                     :reasons first :reason))))
  (let [error (ex-info "Unrelated analysis failure" {:type ::unexpected})]
    (with-redefs [a/instance-with-site-ref (fn [& _] (throw error))]
      (is (identical? error (try (c/compile-model logistic)
                                 (catch clojure.lang.ExceptionInfo e e)))))))

(deftest eager-evaluation-must-survive-on-every-path
  (let [model (a/model [kind]
                       (let [x (sample (dist/normal 0 1) :id :x)]
                         (if (= kind :branch)
                           (let [v (nth [1] (int x))] (if (neg? x) v false))
                           (if (= kind :vector)
                             (nth [x (do [(nth [1] (int x))] nil)] 0)
                             (if (= kind :missing)
                               (nth [x (do (nth [1 nil] (int x)) nil)] 0)
                               (if (= kind :keys)
                                 (nth [x (do {nil :a (identity x) :b x :c} nil)] 0)
                                 (loop [i (nth [x 0] 1) v 0]
                                   (if (zero? i) (recur 1 (nth [1] (int x))) x))))))))]
    (doseq [kind [:branch :vector :missing :keys :recur]]
      (is (= :trace (:backend (infer/explain-inference (a/application model kind) {:method :rmh}))) (str kind))
      (is (thrown? clojure.lang.ExceptionInfo (c/compile-model model kind)) (str kind)))))

(deftest nested-laws-use-the-site-constructor-contract
  (let [model (a/model []
                       (let [x (sample (dist/normal 0.0 1.0) :id :x)
                             rate (Math/exp x)
                             lifetime (dist/censored (dist/weibull 2.0 rate) 0.0 1.5)
                             counts (dist/zero-inflated 0.35 (dist/poisson rate))]
                         (observe lifetime 1.5 :id :end)
                         (observe counts 0 :id :zero)
                         (observe counts 4 :id :count)
                         (observe (dist/hurdle 0.2 (dist/poisson rate)) 3 :id :hurdle)
                         x))
        graph (c/automatic-graph model [])
        {:keys [size score!]} (c/compile-graph model [] :pointwise graph)
        joint (:log-density (c/compile-graph model [] :deferred graph))]
    (doseq [opts [{:method :rmh} {:method :tempered :proposal :independent}]]
      (is (= :compiled (:backend (infer/explain-inference (a/application model) opts)))))
    (doseq [x [-0.5 0.0 1.2]]
      (let [rate (Math/exp x)
            counts (dist/zero-inflated 0.35 (dist/poisson rate))
            terms [(dist/logpdf (dist/normal 0.0 1.0) x)
                   (dist/logpdf (dist/censored (dist/weibull 2.0 rate) 0.0 1.5) 1.5)
                   (dist/logpdf counts 0)
                   (dist/logpdf counts 4)
                   (dist/logpdf (dist/hurdle 0.2 (dist/poisson rate)) 3)]]
        (is (= terms (drop 2 (score! (double-array [x]) (double-array size)))))
        (is (= (reduce + 0.0 terms) (joint (double-array [x]))))))))

(deftest nested-laws-are-not-invoked-by-inspection
  (let [model (a/model []
                       (let [x (sample (dist/normal 0 1) :id :x)
                             law (dist/weibull 2.0 1.0)]
                         (observe law 0.2 :id :reading)
                         x))
        opaque (a/model []
                        (let [x (sample (dist/normal 0 1) :id :x)
                              law (dist/zero-inflated 0.1 (dist/draw (dist/normal x 1.0)))]
                          (observe law 0 :id :bad)
                          x))]
    (with-redefs [dist/weibull (fn [& _] (throw (AssertionError. "speculative constructor")))]
      (is (= :compiled (:backend (infer/explain-inference (a/application model) {:method :rmh})))))
    (is (= :trace (:backend (infer/explain-inference (a/application opaque) {:method :rmh}))))))

(deftest unused-laws-do-not-lose-validation
  (let [model (a/model [ys]
                       (let [x (sample (dist/normal 0 1) :id :x)
                             law (dist/weibull 2.0 x)]
                         (loop [i 0]
                           (when (< i (count ys))
                             (observe law (nth ys i) :id [:y i])
                             (recur (inc i))))
                         x))]
    (is (= :trace (:backend (infer/explain-inference (a/application model []) {:method :rmh}))))
    (is (= :compiled (:backend (infer/explain-inference (a/application model [1.0]) {:method :rmh}))))))

(deftest automatic-inspection-tracks-even-foldable-constructors
  (let [unused (a/model []
                        (let [x (sample (dist/normal 0 1) :id :x)
                              _ (dist/normal 0 x)
                              law (dist/weibull 2 1)]
                          (observe law 1.0 :id :y)
                          x))]
    (check-explicit-refusal unused :unused-constructor)
    (doseq [opts [{:method :rmh} {:method :tempered :proposal :independent}]]
      (is (= :unused-constructor (-> (infer/explain-inference (a/application unused) opts)
                                     :reasons first :reason)))))
  (let [nested (a/model []
                        (let [x (sample (dist/normal 0 1) :id :x)
                              law (dist/hurdle 0.2 (dist/poisson 1.0))]
                          (observe law 1 :id :y)
                          x))]
    (doseq [opts [{:method :rmh} {:method :tempered :proposal :independent}]]
      (with-redefs [dist/poisson (fn [& _] (throw (AssertionError. "speculative nested constructor")))]
        (is (= :compiled (:backend (infer/explain-inference (a/application nested) opts))))))))

(deftest constructor-evaluation-follows-control-flow
  (let [model (a/model []
                       (let [x (sample (dist/normal 0 1) :id :x)
                             law (if (pos? x) (dist/normal x 1) (dist/normal x 2))]
                         (observe (identity law) 1 :id :y)
                         x))
        joint (:log-density (c/compile-model model))]
    (doseq [opts [{:method :rmh} {:method :tempered :proposal :independent}]]
      (is (= :compiled (:backend (infer/explain-inference (a/application model) opts)))))
    (doseq [x [-1.0 1.0]]
      (is (= (+ (dist/logpdf (dist/normal 0 1) x)
                (dist/logpdf (dist/normal x (if (pos? x) 1 2)) 1))
             (joint (double-array [x]))))))
  (let [model (a/model []
                       (let [x (sample (dist/normal 0 1) :id :x)
                             law (dist/normal 0 1)
                             _ (long law)]
                         (observe law 1 :id :y)
                         x))]
    (is (thrown? clojure.lang.ExceptionInfo (c/compile-model model)))
    (doseq [opts [{:method :rmh} {:method :tempered :proposal :independent}]]
      (is (= :discarded-expression (-> (infer/explain-inference (a/application model) opts)
                                       :reasons first :reason))))))

(deftest explicit-compilation-cannot-discard-opaque-work
  (let [calls (atom 0)
        callback (fn [] (swap! calls inc))
        opaque (a/model [f] (f) (sample (dist/normal 0 1) :id :x))
        protected (a/model [f]
                           (try (sample (dist/normal 0 1) :id :x)
                                (finally (f))))
        initialized (a/model [x] (sample (dist/normal 0 1) :id :x :init x))]
    (doseq [[model arg] [[opaque callback] [protected callback] [initialized 2.0]]]
      (is (= :trace (:backend (infer/explain-inference (a/application model arg) {:method :rmh}))))
      (doseq [compile-fn [c/compile-model c/compile-density c/compile-pointwise]]
        (is (= ::c/not-static
               (try (compile-fn model arg) nil
                    (catch clojure.lang.ExceptionInfo e (:type (ex-data e))))))))
    (is (zero? @calls))))

(deftest preserve-law-validation-before-nested-sites
  (doseq [model [(a/model []
                          (observe (dist/normal 0 -1) (do (sample (dist/normal 0 -2) :id :aux) 0.0) :id :y)
                          1)
                 (a/model []
                          (let [x (sample (dist/normal 0 1) :id :x)
                                law (dist/normal 0 -1)]
                            (observe law (do (sample (dist/normal 0 -2) :id :aux) 0.0) :id :y)
                            x))]]
    (let [plan (infer/explain-inference (a/application model) {:method :rmh})]
      (is (= :trace (:backend plan)))
      (is (= :nested-site-after-law (-> plan :reasons first :reason))))
    (check-explicit-refusal model :nested-site-after-law)
    (is (= -1 (try (b/run-infer 12 model)
                   (catch clojure.lang.ExceptionInfo e (-> e ex-data :parameters :sigma)))))))

(deftest unsupported-math-cannot-disappear-from-a-compiled-model
  (let [model (a/model []
                       (let [x (sample (dist/normal 0 1) :id :x)]
                         (Math/floorDiv (long 1) (long 0))
                         x))]
    (is (= :trace (:backend (infer/explain-inference (a/application model) {:method :rmh}))))
    (doseq [compile-fn [c/compile-model c/compile-density c/compile-pointwise]]
      (is (= ::c/not-static
             (try (compile-fn model) nil
                  (catch clojure.lang.ExceptionInfo e (:type (ex-data e)))))))))
