(ns org.replikativ.foerster.gfi-test
  "Gen's weight identities for `inference.gfi`, checked by hand on small
  models, and MH-by-selection against an analytic posterior."
  (:require [org.replikativ.foerster.runtime.async :as async :refer [await-op]]
            [org.replikativ.foerster.runtime.scope :as scope]
            [clojure.test :refer [deftest is testing]]
            [org.replikativ.foerster.runtime.gfi :as gfi]
            [org.replikativ.spindel.select :as sel]
            [org.replikativ.foerster.runtime.trace :as itrace]
            [org.replikativ.foerster.weights :as weights]
            [org.replikativ.foerster.effects :refer [sample observe]]
            [org.replikativ.spindel.core :as spindel :refer [task]]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.random :as random]))

(defn- await-cps [operation]
  (let [result (promise)]
    ((async/op-of operation) #(deliver result [:ok %]) #(deliver result [:error %]))
    (let [outcome (deref result 20000 ::timeout)]
      (when (= ::timeout outcome)
        (throw (ex-info "CPS operation timed out" {})))
      (if (= :ok (first outcome)) (second outcome) (throw (second outcome))))))

(defmacro ^:private with-root [[root] & body]
  `(let [~root (spindel/world)]
     (try
       ~@body
       (finally
         (spindel/release-world! ~root)))))

(defn- lp [dist v] (dist/logpdf dist v))

(defn- close? [a b] (< (Math/abs (- a b)) 1e-9))

(defn- hierarchical
  "x ~ N(0,1), z | x ~ N(x,1), y = 2 | z ~ N(z,1): x | y ~ N(2/3, 2/3)."
  [root]
  (task
   (let [x (sample (dist/normal 0.0 1.0) :id :x)
         z (sample (dist/normal x 1.0) :id :z)]
     (observe (dist/normal z 1.0) 2.0 :id :y)
     x)))

(defn- switch
  "Which latent exists depends on b."
  [root]
  (task
   (let [b (sample (dist/flip 0.5) :id :b)
         v (if b
             (sample (dist/normal 0.0 1.0) :id :v0)
             (sample (dist/normal 5.0 1.0) :id :v1))]
     (observe (dist/normal v 1.0) 5.0 :id :y)
     b)))

(deftest assess-is-the-log-joint
  (with-root [root]
    (let [{:keys [weight result]} (await-cps (gfi/assess (fn [] (hierarchical root)) {:x 0.5 :z 1.5}))]
      (is (= 0.5 result))
      (is (close? weight (+ (lp (dist/normal 0.0 1.0) 0.5)
                            (lp (dist/normal 0.5 1.0) 1.5)
                            (lp (dist/normal 1.5 1.0) 2.0)))))
    (testing "a free sample site is an error"
      (is (thrown-with-msg? clojure.lang.ExceptionInfo #"every sample site"
                            (await-cps (gfi/assess (fn [] (hierarchical root)) {:x 0.5})))))))

(deftest generate-weighs-by-the-constrained-and-observed-sites
  (with-root [root]
    (let [{t :trace w :weight} (await-cps (gfi/generate (fn [] (hierarchical root)) {:z 1.5}))
          x (:trace/result t)]
      (is (close? w (+ (lp (dist/normal x 1.0) 1.5) (lp (dist/normal 1.5 1.0) 2.0))))
      (is (= [:x] (itrace/latent-addresses t)))
      (await-cps (gfi/close! t)))))

(deftest update-keeps-rescores-and-discards
  (with-root [root]
    (testing "a constrained upstream site: z is kept and rescored, nothing fresh"
      (let [{t :trace} (await-cps (gfi/generate (fn [] (hierarchical root)) {:x 0.5 :z 1.5}))
            {t' :trace w :weight d :discard} (await-cps (gfi/update t {:x -0.5}))]
        (is (= -0.5 (:trace/result t')))
        (is (close? w (- (+ (lp (dist/normal 0.0 1.0) -0.5) (lp (dist/normal -0.5 1.0) 1.5))
                         (+ (lp (dist/normal 0.0 1.0) 0.5) (lp (dist/normal 0.5 1.0) 1.5)))))
        (is (= {:x 0.5} d) "the overwritten value of a constrained choice")
        (await-cps (gfi/close! t))))
    (testing "a branch change: the old branch's site is discarded, the new one drawn"
      (let [{t :trace} (await-cps (gfi/generate (fn [] (switch root)) {:b true :v0 0.3}))
            {t' :trace w :weight d :discard} (await-cps (gfi/update t {:b false}))
            v1 (get (itrace/choices t') :v1)]
        (is (false? (:trace/result t')))
        (is (number? v1))
        (is (not (contains? (itrace/choices t') :v0)))
        (is (= {:b true :v0 0.3} d) "the overwritten b and the site no longer reached")
        ;; log p(t') − log p(t) − log q(v1): v1's prior cancels against its draw
        (is (close? w (- (+ (lp (dist/flip 0.5) false) (lp (dist/normal v1 1.0) 5.0))
                         (+ (lp (dist/flip 0.5) true) (lp (dist/normal 0.0 1.0) 0.3)
                            (lp (dist/normal 0.3 1.0) 5.0)))))
        (await-cps (gfi/close! t))))))

(deftest regenerate-is-mh-by-selection
  (with-root [root]
    (testing "regenerating nothing is the identity"
      (let [t (await-cps (gfi/simulate (fn [] (hierarchical root))))]
        (is (identical? t (:trace (await-cps (gfi/regenerate t #{})))))
        (await-cps (gfi/close! t))))
    (testing "a selector selects like the set of its addresses"
      (let [t (await-cps (gfi/simulate (fn [] (hierarchical root))))
            {t' :trace} (await-cps (gfi/regenerate t (sel/id :z)))]
        (is (= (get (itrace/choices t) :x) (get (itrace/choices t') :x)) "x kept")
        (await-cps (gfi/close! t))))
    (testing "alternating x and z moves sample x | y ~ N(2/3, 2/3)"
      (random/set-seed! 7)
      (let [xs (loop [t (await-cps (gfi/simulate (fn [] (hierarchical root))))
                      i 0
                      xs []]
                 (if (= i 4000)
                   (do (await-cps (gfi/close! t)) xs)
                   (let [{t' :trace} (await-cps (gfi/mh t (if (even? i) #{:x} #{:z})))]
                     (recur t' (inc i) (if (> i 1000) (conj xs (:trace/result t')) xs)))))
            n (count xs)
            mean (/ (reduce + xs) n)
            var (/ (reduce + (map #(let [d (- % mean)] (* d d)) xs)) n)]
        (is (< (Math/abs (- mean (/ 2.0 3))) 0.12) (str "mean " mean))
        (is (< (Math/abs (- var (/ 2.0 3))) 0.15) (str "variance " var))))))

(deftest importance-sampling-by-generate-estimates-the-evidence
  ;; y = 2 with y ~ N(0, 3): log Z = log N(2; 0, √3)
  (random/set-seed! 11)
  (with-root [root]
    (let [ws (vec (repeatedly 1500 (fn []
                                     (let [{t :trace w :weight} (await-cps (gfi/generate (fn [] (hierarchical root)) {}))]
                                       (await-cps (gfi/close! t))
                                       w))))
          log-z (weights/log-mean-exp ws)]
      ;; over seeds the estimate's error has sd ≈ 0.026 and no bias: 3σ
      (is (< (Math/abs (- log-z (lp (dist/normal 0.0 (Math/sqrt 3.0)) 2.0))) 0.08)
          (str "log Z " log-z)))))

(deftest a-failing-program-rejects
  (with-root [root]
    (let [model (fn [] (task (throw (ex-info "boom" {}))))
          outcome (try (await-cps (gfi/simulate model)) (catch Exception e e))]
      (is (= :org.replikativ.foerster.runtime.gfi/model-failed (:type (ex-data outcome))))
      (is (= "boom" (ex-message (ex-cause outcome)))))))

(defn- outcomes
  "What simulate, generate, assess and run-policy resolve for `model`, each
  seeded, as plain values; `run` awaits a CPS operation."
  [model run]
  (let [t (run (gfi/simulate model {:seed [1 2]}))
        g (run (gfi/generate model {:x 0.25} {:seed [3 4]}))
        a (run (gfi/assess model {:x 0.5 :z 1.5}))
        p (run (gfi/run-policy model (itrace/policy {:simulate-observed? true}) {:seed [5 6]}))]
    (doseq [trace [t (:trace g) p]] (run (gfi/close! trace)))
    {:simulate (itrace/choices t) :generate [(itrace/choices (:trace g)) (:weight g)]
     :assess a :run-policy (itrace/choices p)}))

(deftest operations-start-from-a-task-body
  ;; the root world and session are made when the operation starts, as host
  ;; code: a task body may call them and await-op the result
  (with-root [root]
    (let [model (fn [] (hierarchical root))
          host (outcomes model await-cps)
          body (binding [spindel/*world* root]
                 (spindel/value
                  (task (let [t (await-op (gfi/simulate model {:seed [1 2]}))
                              g (await-op (gfi/generate model {:x 0.25} {:seed [3 4]}))
                              a (await-op (gfi/assess model {:x 0.5 :z 1.5}))
                              p (await-op (gfi/run-policy model (itrace/policy {:simulate-observed? true})
                                                          {:seed [5 6]}))]
                          (await-op (gfi/close! t))
                          (await-op (gfi/close! (:trace g)))
                          (await-op (gfi/close! p))
                          {:simulate (itrace/choices t) :generate [(itrace/choices (:trace g)) (:weight g)]
                           :assess a :run-policy (itrace/choices p)}))
                  20000 ::timeout))]
      (is (= host body)))))

(deftest a-seeded-program-draws-the-session-seeds-where-it-calls
  ;; the session's seed comes from the generator current at the call, not
  ;; where the operation starts: operations made in one order and started in
  ;; the other draw what they would have started in program order
  (let [model (fn [] (hierarchical nil))
        in-order (do (random/set-seed! 7)
                     (let [a (await-cps (gfi/simulate model)) b (await-cps (gfi/simulate model))]
                       (mapv #(do (await-cps (gfi/close! %)) (itrace/choices %)) [a b])))
        reversed (do (random/set-seed! 7)
                     (let [op-a (gfi/simulate model) op-b (gfi/simulate model)
                           b (await-cps op-b) a (await-cps op-a)]
                       (mapv #(do (await-cps (gfi/close! %)) (itrace/choices %)) [a b])))]
    (is (= in-order reversed))
    (is (not= (first in-order) (second in-order)))))

(deftest failing-to-make-the-run-rejects
  (let [closed (doto (scope/create) (swap! assoc :phase :closed))
        op (gfi/simulate (fn [] (hierarchical nil)) {:inference-scope closed})
        outcome (try (await-cps op) (catch Exception e e))]
    (is (= ::scope/closed (:type (ex-data outcome))))))
