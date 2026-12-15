(ns org.replikativ.foerster.ordered-force-test
  (:require [clojure.test :refer [deftest is]]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [deterministic observe sample]]
            [org.replikativ.foerster.moves.hmc :as hmc]
            [org.replikativ.foerster.moves.kernel :as k]
            [org.replikativ.foerster.ordered.force :as force]
            [org.replikativ.foerster.ordered.joint :as joint]
            [org.replikativ.foerster.ordered.numeric :as numeric]
            [org.replikativ.foerster.ordered.residual :as residual]
            [org.replikativ.foerster.random :as random]
            [org.replikativ.foerster.runtime.async :as async]
            [org.replikativ.foerster.runtime.trace :as trace]
            [org.replikativ.spindel.core :as sp]
            [org.replikativ.spindel.savepoint :as savepoint]))

(def model
  (a/model [reading]
           (let [y (deterministic (sp/await (sp/task reading)) :id :input)
                 x (sample (d/normal 0 1) :id :x)]
             (observe (d/normal x 1) y :id :local)
             (let [v (sp/await (sp/task x))]
               (observe (d/normal v 1) 2.0 :id :remote)
               x))))

(defn- await-op [op]
  (let [p (promise)]
    ((async/op-of op) #(deliver p [:ok %]) #(deliver p [:error %]))
    (let [[k v] (deref p 15000 [:timeout nil])]
      (case k :ok v :error (throw v) :timeout (throw (ex-info "Timeout" {}))))))

(defn- with-trace [app f]
  (let [root (sp/world)
        session (savepoint/open! root {:seed [7 33]})]
    (try
      (f (await-op (trace/run session app (trace/policy {:init? true}) {:anchor? trace/anchor?})))
      (finally
        (await-op (savepoint/close-op session))
        (sp/release-world! root)
        (is (sp/await-complete root 10000 false))))))

(defn- refusal [f]
  (try (f) nil (catch clojure.lang.ExceptionInfo e (:reason (ex-data e)))))

(deftest prefix-binding
  (let [app (a/application model 1.0)
        plan (force/plan app :x)
        builds (atom 0)
        bindings (atom 0)
        bind (fn [segments] (swap! bindings inc)
               {:score (fn [x] (reduce + (map #(numeric/interpret % [x]) segments)))})
        prepared (force/prepare app :x (fn [segments]
                                         (swap! builds inc)
                                         (assoc (bind segments) :bind bind)))]
    (is (= [[:recorded :input]] (:sources plan)))
    (doseq [reading [1.0 -3.0 2.0]]
      (with-trace (a/application model reading)
        (fn [t]
          (let [exec (prepared t)]
            (is (identical? exec (prepared t)))
            (is (< (abs (- ((:score exec) 0.3)
                           (+ (d/logpdf (d/normal 0 1) 0.3)
                              (d/logpdf (d/normal 0.3 1) reading)))) 1.0e-10)))
          (is (= :not-in-prefix
                 (refusal #(prepared (assoc t :trace/order [:x :input :local :remote])))))
          (is (= :not-in-prefix
                 (refusal #(prepared (update t :trace/entries dissoc :input)))))
          (is (= :unsupported-target
                 (refusal #(prepared (assoc-in t [:trace/entries :x :savepoint] nil))))))))
    (is (= [1 3] [@builds @bindings]))))

(deftest full-trace-ratio
  (let [app (a/application model -2.0)
        force-at (fn [_] {:value+grad (fn [q] [0.0 [(- -2.0 (* 2 (first q)))]])})
        kernel (force/kernel 1 :x force-at {:steps 1 :step-size 0.25})]
    (with-trace app
      (fn [t]
        (let [q (:trace/result t)
              p (random/in-world-stream (:trace/world t) [::hmc/momentum :x 3]
                                        #(d/draw (d/normal 0.0 1.0)))
              half (+ p (* 0.125 (- -2.0 (* 2 q))))
              next-q (+ q (* 0.25 half))
              next-p (+ half (* 0.125 (- -2.0 (* 2 next-q))))
              ;; Constants drop out. The two likelihoods have opposite means.
              expected (+ (* 1.5 (- (* q q) (* next-q next-q)))
                          (* 0.5 (- (* p p) (* next-p next-p))))
              result (await-op ((k/custom-step kernel) t {:iteration 3}))]
          (is (< (abs (- expected (:log-ratio result))) 1.0e-10))
          (is (= (if (:accepted? result) next-q q) (get-in result [:trace :trace/result]))))))))

(deftest no-implicit-capture
  (let [raw (a/model [] (let [input (sp/await (sp/task 0.0))]
                          (sample (d/normal input 1) :id :x)))]
    (is (= :missing-snapshot (refusal #(force/plan (a/application raw) :x))))
    (is (= :ambiguous-target (refusal #(force/plan (a/application model 0.0) :missing))))))

(def pair
  (a/model []
           (let [x (sample (d/normal 0 1) :id :x)
                 z (sample (d/normal x 1) :id :z)
                 v (sp/await (sp/task (+ x z)))]
             (observe (d/normal v 1) 0.0 :id :remote)
             [x z])))

(def conditional (a/model []
                          (let [x (sample (d/normal 0 1) :id :x)]
                            (if (pos? x) (sample (d/normal 0 1) :id :z) x))))
(def fenced (a/model []
                     (let [x (sample (d/normal 0 1) :id :x)
                           y (sp/await (sp/task x))]
                       (sample (d/normal y 1) :id :z))))
(def bounded (a/model [] [(sample (d/normal 0 1) :id :x)
                          (sample (d/uniform 0 1) :id :z)]))
(deftest joint-evidence
  (let [captured (a/model [] (sample (d/normal 0 1) :id :extra))]
    (is (= [[:x :z]] (joint/groups (a/application pair))))
    (doseq [app [(a/application conditional) (a/application fenced) (a/application bounded) (a/application captured) (fn [] nil)]]
      (is (empty? (joint/groups app)))
      (is (= :unsupported-group (refusal #(joint/kernel app [:x :z] [[1 0] [0 1]])))))))

(deftest joint-ratio
  (let [app (a/application pair)
        cov [[0.25 0.1] [0.1 0.25]]
        step (k/custom-step (joint/kernel app [:x :z] cov))
        score (fn [[x z]] (* -0.5 (+ (* x x) (* (- z x) (- z x)) (* (+ x z) (+ x z)))))]
    (with-trace app
      (fn [t]
        (doseq [bad [(assoc t :trace/order [:z :x]) (update t :trace/entries dissoc :z)
                     (assoc-in t [:trace/entries :x :note :constrained?] true)]]
          (is (= :unsupported-context (refusal #(step bad {:iteration 0})))))
        (let [old (:trace/result t)
              delta (random/in-world-stream (:trace/world t) [::joint/joint [:x :z] 3]
                                            #(d/draw (d/mvn [0 0] cov)))
              next-q (mapv + old delta)
              result (await-op (step t {:iteration 3}))]
          (is (< (abs (- (- (score next-q) (score old)) (:log-ratio result))) 1e-10))
          (is (= (if (:accepted? result) next-q old) (get-in result [:trace :trace/result]))))))))

(def mixed-laws
  (a/model []
           (let [x (sample (d/cauchy 0 1) :id :x)
                 z (sample (d/student-t 5) :id :z)
                 v (sp/await (sp/task (+ x z)))
                 u (sample (d/normal v 1) :id :u)
                 w (sample (d/normal u 1) :id :w)]
             [x z u w])))

(def disappears
  (a/model []
           (let [x (sample (d/normal 2 0.01) :id :x)]
             (if (pos? x) (sample (d/normal 0 1) :id :z) x))))

(deftest joint-fences-and-reverse-guard
  (is (= [[:x :z] [:u :w]] (joint/groups (a/application mixed-laws))))
  (is (empty? (joint/groups (a/application disappears))))
  ;; Deliberately supply a trace from another application with the same
  ;; starting addresses. Force an actual replay that loses the second site.
  (let [cov [[16 0] [0 1]]
        step (k/custom-step (joint/kernel (a/application pair) [:x :z] cov))]
    (with-trace (a/application disappears)
      (fn [t]
        (let [x (get-in t [:trace/entries :x :value])
              law (d/mvn [0 0] cov)
              iteration (first (filter (fn [i]
                                         (neg? (+ x (first (random/in-world-stream
                                                            (:trace/world t) [::joint/joint [:x :z] i]
                                                            #(d/draw law))))))
                                       (range 100)))
              result (await-op (step t {:iteration iteration}))]
          (is (some? iteration))
          (is (= ##-Inf (:log-ratio result)))
          (is (false? (:accepted? result)))
          (is (identical? t (:trace result))))))))

(deftest joint-trajectory-ratio
  (let [app (a/application pair)
        ;; Deliberately omit the likelihood and the x -> z dependence.
        binding {:addresses [:x :z] :value+grad (fn [q] [nil (mapv - q)])}
        step (k/custom-step (joint/trajectory app binding 0.25 1))
        score (fn [[x z]] (* -0.5 (+ (* x x) (* (- z x) (- z x)) (* (+ x z) (+ x z)))))
        kinetic (fn [p] (* 0.5 (reduce + (map * p p))))]
    (is (= :invalid-integrator (refusal #(joint/trajectory app binding 0.25 0))))
    (is (= :unsupported-group (refusal #(joint/trajectory app (assoc binding :addresses [:z :x]) 0.25 1))))
    (with-trace app
      (fn [t]
        (let [q (:trace/result t)
              p (random/in-world-stream (:trace/world t) [::hmc/momentum :x 4]
                                        #(vec (repeatedly 2 (fn [] (d/draw (d/normal 0.0 1.0))))))
              half (mapv #(- %1 (* 0.125 %2)) p q)
              next-q (mapv #(+ %1 (* 0.25 %2)) q half)
              next-p (mapv #(- %1 (* 0.125 %2)) half next-q)
              expected (+ (- (score next-q) (score q)) (- (kinetic p) (kinetic next-p)))
              result (await-op (step t {:iteration 4}))]
          (is (< (abs (- expected (:log-ratio result))) 1e-10))
          (is (:incomplete-target? result))
          (is (= (if (:accepted? result) next-q q) (get-in result [:trace :trace/result]))))))))

(deftest joint-trajectory-missing-target
  (with-trace (a/application disappears)
    (fn [t]
      (let [force {:addresses [:x :z] :value+grad (fn [_] [nil [-100.0 0.0]])}
            step (k/custom-step (joint/trajectory (a/application pair) force 1.0 1))
            result (await-op (step t {:iteration 5}))]
        (is (= ##-Inf (:log-ratio result)))
        (is (identical? t (:trace result)))))))

(sp/defeffect sensor [[calls mode value] _]
  (swap! calls inc)
  (case mode
    :direct [:value value]
    :delayed [:external (fn [complete!] (future (complete! value)) nil)]))

(def sensor-model
  (a/model [calls mode reading]
           (let [y (deterministic (sensor calls mode reading) :id :input)
                 x (sample (d/normal 0 1) :id :x)]
             (observe (d/normal x 1) y :id :local)
             x)))

(deftest custom-effect-prefix
  (doseq [mode [:direct :delayed]]
    (let [calls (atom 0)
          app (a/application sensor-model calls mode 2.0)
          force-at (force/prepare app :x (fn [segments]
                                          {:score (fn [x] (reduce + (map #(numeric/interpret % [x]) segments)))}))]
      (is (zero? @calls))
      (with-trace app
        (fn [t]
          (is (= 1 @calls))
          (let [score (:score (force-at t))]
            (doseq [x [-1.0 0.3 1.2]]
              (is (< (abs (- (score x)
                             (+ (d/logpdf (d/normal 0 1) x)
                                (d/logpdf (d/normal x 1) 2.0)))) 1.0e-10))))
          (is (= 1 @calls)))))))

(def driven-simulator
  (a/model [calls mode inputs]
           (let [forcing (deterministic (sensor calls mode inputs) :id :forcing)
                 theta (sample (d/normal 0 1) :id :theta)
                 state (loop [i 0 state 0.0]
                         (if (< i (count forcing))
                           (recur (inc i) (+ (* theta state) (nth forcing i)))
                           state))]
             (observe (d/normal state 0.5) 1.0 :id :measurement)
             state)))

(deftest simulator-between-effects
  (doseq [mode [:direct :delayed]
          inputs [[] [2.0] [0.5 0.25 -1.0 2.0] (vec (repeat 64 0.125))]]
    (let [calls (atom 0)
          app (a/application driven-simulator calls mode inputs)
          simulate (fn [theta] (reduce #(+ (* theta %1) %2) 0.0 inputs))
          force-at (force/prepare app :theta residual/specialize-folds
                                  (fn [segments]
                                    (fn [x] (reduce + (map #(numeric/interpret % [x]) segments)))))]
      (is (zero? @calls))
      (with-trace app
        (fn [t]
          (is (= (simulate (get-in t [:trace/entries :theta :value])) (:trace/result t)))
          (let [score (force-at t)]
            (doseq [x [-0.75 0.0 0.5]]
              (is (< (abs (- (score x)
                             (+ (d/logpdf (d/normal 0 1) x)
                                (d/logpdf (d/normal (simulate x) 0.5) 1.0)))) 1.0e-10))))
          (is (= 1 @calls)))))))

(deftest folded-simulator
  (let [plan (force/plan (a/application driven-simulator (atom 0) :direct []) :theta)
        compile-data #(residual/specialize-folds (:score plan) [%] 10001)
        shape (atom nil)]
    (doseq [n [0 1 64 10000]
            :let [inputs (mapv #(Math/sin (* 0.1 %)) (range n))
                  segments (compile-data inputs)
                  body (:body (last segments))]]
      (when (pos? n)
        (is (= n (get-in (last segments) [:folds 0 :size])))
        (is (= body (or @shape (reset! shape body)))))
      (doseq [x [-0.75 0.0 0.875]]
        (let [result (reduce #(+ (* x %1) %2) 0.0 inputs)]
          (is (< (abs (- (reduce + (map #(numeric/interpret % [x]) segments))
                         (+ (d/logpdf (d/normal 0 1) x)
                            (d/logpdf (d/normal result 0.5) 1.0)))) 1.0e-10)))))
    (is (= :loop-budget
           (refusal #(residual/specialize-folds (:score plan) [[1.0 2.0]] 2))))))

(deftest fold-verification
  (let [step [:add [:carry 0] [:input 0]]
        fold [:fold 0 [:states [:literal 0.0]] [:states step] 0]
        r {:size 1 :addresses [:x] :columns []
           :folds {0 {:size 2 :columns [(double-array [2.0 3.0])]}}
           :body [:ordered-sum fold]}]
    (is (= 5.0 (numeric/interpret (numeric/verify-folds! r) [1.0])))
    (is (= :unsupported-fold (refusal #(numeric/verify! r))))
    (is (= :invalid-fold (refusal #(numeric/verify-folds! (assoc-in r [:folds 0 :size] 3)))))
    (doseq [[node expected] [[[:carry 0] :unbound-carry]
                             [[:input 0] :invalid-input]
                             [(assoc fold 2 [:states [:carry 0]]) :unbound-carry]
                             [(assoc fold 3 [:states [:input 1]]) :invalid-input]
                             [(assoc fold 3 [:states fold]) :invalid-fold]
                             [(assoc fold 3 [:states [:theta 1]]) :invalid-coordinate]]]
      (is (= expected (refusal #(numeric/verify-folds! (assoc r :body [:ordered-sum node]))))))))

(deftest fold-requires-uniform-transition
  (let [model (a/model []
                       (let [x (sample (d/normal 0 1) :id :x)
                             s (loop [i 0 s 1.0]
                                 (if (< i 5)
                                   (recur (inc i) (if (zero? i) (+ x s) (* x s)))
                                   s))]
                         (observe (d/normal s 1) 1.0 :id :y)
                         x))
        {:keys [score]} (force/plan (a/application model) :x)]
    (is (= :varying-transition (refusal #(residual/specialize-folds score [] 100))))
    (is (seq (residual/specialize score [] 100)))))

(deftest scan-score-is-additive
  (let [fold [:fold 0 [:states [:literal 1.0] [:literal 0.0]]
              [:states [:carry 0] [:add [:carry 1] [:carry 0]]] 1]
        scan {:body [:ordered-scan fold] :folds {0 {:columns [] :size 2}}
              :size 1 :columns [] :addresses [:x]}
        prior {:body [:ordered-sum [:literal 1.0e16]] :size 1 :columns [] :addresses [:x]}]
    (is (= 2.0 (numeric/interpret (numeric/verify-folds! scan) [0.0])))
    (is (= 1.0e16 (numeric/interpret-series [prior scan] [0.0])))
    (doseq [bad [(assoc-in fold [3 1] [:carry 1])
                 (assoc-in fold [3 2 0] :multiply)
                 (assoc-in fold [3 2 2] [:carry 1])]]
      (is (= :invalid-scan
             (refusal #(numeric/verify-folds! (assoc scan :body [:ordered-scan bad]))))))))

(deftest observed-simulator
  (let [m (a/model [ys]
                   (let [theta (sample (d/normal 0 1) :id :theta)]
                     (loop [i 0 p 0.25 v 0.5]
                       (when (< i (count ys))
                         (observe (d/normal p 1) (nth ys i) :id [:position i])
                         (observe (d/normal v 1) 0.0 :id [:velocity i])
                         (recur (inc i) (+ p v) (* theta v))))
                     theta))
        ys [1.0 -2.0 3.0]
        plan (:score (force/plan (a/application m ys) :theta))
        segments (residual/specialize-folds plan [ys] 10)]
    (is (= [:ordered-sum :ordered-scan] (mapv #(first (:body %)) segments)))
    (doseq [theta [-0.5 0.0 0.875]]
      (let [reference (loop [xs (seq ys) p 0.25 v 0.5 s (d/logpdf (d/normal 0 1) theta)]
                        (if xs
                          (recur (next xs) (+ p v) (* theta v)
                                 (+ s (d/logpdf (d/normal p 1) (first xs))
                                    (d/logpdf (d/normal v 1) 0.0)))
                          s))]
        (is (< (abs (- reference (numeric/interpret-series segments [theta]))) 1e-10)))))
  (let [m (a/model []
                   (let [x (sample (d/normal 0 1) :id :x)]
                     (loop [i 0 p 0.0]
                       (when (< i 2)
                         (observe (d/normal p 1) 0.0 :id :duplicate)
                         (recur (inc i) (+ p x))))
                     x))
        plan (:score (force/plan (a/application m) :x))]
    (is (= :duplicate-address (refusal #(residual/specialize-folds plan [] 10))))))
