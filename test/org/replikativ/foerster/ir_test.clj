(ns org.replikativ.foerster.ir-test
  (:require [clojure.test :refer [deftest is]]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.analysis.ir :as ir]
            [org.replikativ.foerster.benchmark-test :as b]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.foerster.random :as random]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [observe sample]]
            [org.replikativ.foerster.inference.compiled :as c]
            [org.replikativ.foerster.inference.planning :as planning]))

(def plate
  (a/model [ys]
           (let [x (sample (d/normal 0 1) :id :x)]
             (loop [i 0]
               (when (< i (count ys))
                 (observe (d/normal x 1) (nth ys i) :id [:y i])
                 (recur (inc i))))
             x)))

(deftest resolve-once-specialize-many
  (with-redefs [ir/resolve-form (fn [& _] (throw (AssertionError. "re-resolved")))]
    (doseq [ys [[] [2.0] [1.0 3.0]]]
      (let [plan (planning/plan (a/application plate ys) :rmh {})
            score (:log-density (planning/materialize plan))]
        (is (= :compiled (:backend plan)))
        (is (= (inc (count ys)) (count (:sites (a/instance plate ys)))))
        (is (= (reduce + (d/logpdf (d/normal 0 1) 0.5)
                       (map #(d/logpdf (d/normal 0.5 1) %) ys))
               (score (double-array [0.5]))))))))

(deftest concrete-plate-is-interpreted-once
  (let [walk a/walk visits (atom 0)]
    (with-redefs [a/walk (fn [st node]
                           (when (= :site (first node)) (swap! visits inc))
                           (walk st node))]
      (c/automatic-graph plate [(vec (range 64))])
      (is (= 65 @visits)))))

(deftest speculative-loop-rollback
  (with-redefs [a/unroll-budget 1]
    (let [actual (a/instance plate [1.0 2.0 3.0])]
      (is (= [0 1] (sort (keys (:sites actual)))))
      (is (= #{1} (get-in actual [:loops 0 :sites])))
      (is (nil? (get-in actual [:loops 0 :unrolled])))
      (is (= :unresolved-loop (:reason (first (c/refusals actual)))))))
  (let [m (a/model []
                   (loop [i 0]
                     (let [x (sample (d/normal 0 1) :id [:x i])]
                       (if (pos? x) (recur (inc i)) x))))
        g (a/instance m)]
    (is (= 1 (count (:sites g))))
    (is (nil? (get-in g [:loops 0 :unrolled])))))

(deftest shadowing-and-simultaneous-carries
  (let [m (a/model [x]
                   (let [old x
                         x (sample (d/normal x 1) :id :x)
                         old (+ old x)]
                     (loop [i 0 a 1 b 2]
                       (if (< i 3) (recur (inc i) b a) [old x a b]))))
        {:keys [result log-density]} (c/compile-model m 4.0)
        x (double-array [3.0])]
    (is (= [7.0 3.0 2 1] (result x)))
    (is (= (d/logpdf (d/normal 4.0 1) 3.0) (log-density x)))))

(defmacro passthrough [x] x)

(deftest macro-and-opaque-boundaries
  (let [m (a/model [flag]
                   (let [x (sample (d/normal 0 1) :id :x)]
                     (if flag (passthrough x) x)))
        explain #(planning/explain (a/application m %) {:method :rmh})]
    (with-redefs [passthrough (fn [& _] (throw (AssertionError. "re-expanded")))]
      (is (= :compiled (:backend (explain false))))
      (is (= :unknown-macro (-> (explain true) :reasons first :reason)))))
  (is (= :unsupported-form (-> (a/analyze-form nil {:program [:future-op]}) :unknown first :reason))))

(deftest throwing-bindings-run-in-definition-order
  (let [m (a/model []
                   (let [x (sample (d/normal 0 1) :id :x)
                         a (nth [0] (int x))
                         b (/ 1 (int (- x x)))]
                     (observe (d/normal b a) 1 :id :y)
                     [b a]))
        x (double-array [2.0])
        {:keys [result log-density]} (c/compile-model m)
        {:keys [size score!]} (c/compile-pointwise m)]
    (is (thrown? IndexOutOfBoundsException (result x)))
    (is (thrown? IndexOutOfBoundsException (log-density x)))
    (is (thrown? IndexOutOfBoundsException (score! x (double-array size))))
    (is (thrown? ArithmeticException (result (double-array [0.0]))))))

(deftest conditional-instructions-stay-in-their-arm
  (let [m (a/model []
                   (let [x (sample (d/normal 0 1) :id :x)]
                     (if (pos? x)
                       (let [a (nth [0] (int x))
                             b (/ 1 (int (- x x)))]
                         [b a])
                       [x x])))
        f (:result (c/compile-model m))]
    (is (= [-2.0 -2.0] (f (double-array [-2.0]))))
    (is (thrown? IndexOutOfBoundsException (f (double-array [2.0]))))))

(deftest strict-order-across-scoring-chunks
  (let [m (a/model [n]
                   (let [x (sample (d/normal 0 1) :id :x)
                         a (nth [0] (int x))]
                     (observe (d/normal x (/ 1 (int (- x x)))) 0 :id :first)
                     (loop [i 0]
                       (when (< i n)
                         (observe (d/normal x 1) 0 :id [:y i])
                         (recur (inc i))))
                     (observe (d/normal a 1) 0 :id :last)
                     x))]
    (doseq [n [0 130]]
      (let [f (:log-density (c/compile-density m n))]
        (is (thrown? IndexOutOfBoundsException (f (double-array [3.0]))))))))

(deftest validation-belongs-to-the-plan
  (let [calls (atom 0)
        check c/refusals
        app (a/application plate [0.5 1.0])]
    (with-redefs [c/refusals (fn [g] (swap! calls inc) (check g))]
      (let [plan (planning/plan app :rmh {})
            first-run (planning/materialize plan)
            second-run (planning/materialize plan)]
        (is (= 1 @calls))
        (is (not (identical? (:log-density first-run) (:log-density second-run))))
        (is (= ((:log-density first-run) (double-array [0.5]))
               ((:log-density second-run) (double-array [0.5])))))
      (is (not (contains? (planning/explain app {:method :rmh}) ::c/emit)))
      (is (= 2 @calls))
      (is (thrown? clojure.lang.ExceptionInfo (c/compile-graph plate [] :model {})))
      (is (= 3 @calls)))))

(def ^:private recurrence
  (a/model [ys]
           (let [x (sample (d/normal 0.0 1.0) :id :x)
                 u (+ x x)
                 z (sample (d/normal u 1.0) :id :z)
                 v (if (pos? z) (+ u z) (- u z))]
             (loop [i 0 s v]
               (if (< i (count ys))
                 (do (observe (d/normal s 1.0) (nth ys i) :id [:y i])
                     (recur (inc i) (+ s x)))
                 [x z s])))))

(deftest symbolic-carries-match-spindel-execution
  (doseq [ys [[] [0.5] [0.5 1.25 -0.3]]]
    (let [app (a/application recurrence ys)
          plan (planning/plan app :rmh {:pointwise? true})
          {:keys [addresses size result score! sites]} (planning/materialize plan)
          joint (:log-density (c/compile-density recurrence ys))
          reference (b/run-infer 91 #(infer/infer app {:method :rmh :execution :trace
                                                       :iterations 8 :chains 1 :seed [7 4]}))]
      (is (= :compiled (:backend plan)))
      (is (= [:x :z] addresses))
      (is (= (into addresses (map #(vector :y %) (range (count ys)))) (mapv :address sites)))
      (doseq [particle (m/get-contexts reference)]
        (let [trace (m/get-trace particle)
              x (double-array (map #(m/site-value particle %) addresses))
              scores (mapv #(get-in trace [(:address %) :log-prob]) sites)]
          (is (= (m/get-value particle) (result x)))
          (is (= scores (subvec (vec (score! x (double-array size))) 2)))
          (is (= (reduce + 0.0 scores) (joint x))))))))

(deftest explicit-compilation-cannot-discard-opaque-work
  (let [calls (atom 0)
        callback (fn [] (swap! calls inc))
        opaque (a/model [f] (f) (sample (d/normal 0 1) :id :x))
        protected (a/model [f]
                           (try (sample (d/normal 0 1) :id :x)
                                (finally (f))))
        initialized (a/model [x] (sample (d/normal 0 1) :id :x :init x))]
    (doseq [[model arg] [[opaque callback] [protected callback] [initialized 2.0]]]
      (is (= :trace (:backend (planning/explain (a/application model arg) {:method :rmh}))))
      (doseq [compile-fn [c/compile-model c/compile-density c/compile-pointwise]]
        (is (= ::c/not-static
               (try (compile-fn model arg) nil
                    (catch clojure.lang.ExceptionInfo e (:type (ex-data e))))))))
    (is (zero? @calls))))

(deftest resolved-option-positions-and-source-locations
  (let [model (a/model []
                       (let [x (sample (d/normal 0.0 1.0) :id :x)]
                         (sample (d/flip 0.25) :observe false :id :a)
                         (sample (d/normal x 1.0) :id :b :observe 0.5)
                         x))
        definition (:sites (a/graph-of model))
        instance (:sites (c/automatic-graph model []))
        {:keys [size score!]} (c/compile-pointwise model)]
    (is (= [:x :a :b] (mapv (comp :address instance) (range 3))))
    (is (= [false 0.5] (mapv #(get-in instance [% :observed :value]) [1 2])))
    (is (every? integer? (map :loc (vals definition))))
    (is (= (mapv (comp :loc definition) (range 3)) (mapv (comp :loc instance) (range 3))))
    (is (= [(d/logpdf (d/flip 0.25) false) (d/logpdf (d/normal 0 1) 0.5)]
           (subvec (vec (score! (double-array [0.0]) (double-array size))) 3)))))

(defmacro needs-x []
  (if (contains? &env 'x) 'x (throw (ex-info "missing lexical x" {}))))

(deftest resolver-respects-expansion-boundaries
  (is (fn? (a/model [x] (if false (needs-x) x))))
  (let [graph (a/analyze-form '(org.replikativ.foerster.ir-test/needs-x))]
    (is (= :unknown-macro (-> graph :unknown first :reason))))
  (let [graph (a/analyze-form
               `(org.replikativ.spindel.core/with-path [:inner]
                  (sample (d/normal 0 1) :id :x)))]
    (is (= :latent (get-in graph [:sites 0 :kind]))))
  (let [owner (promise)
        m (with-meta (fn []) {::a/owner owner ::a/source {:closed? true :ns 'org.replikativ.foerster.ir-test
                                                          :params [] :body '((needs-x))}})]
    (deliver owner m)
    (with-redefs [ir/resolve-form (fn [& _] (throw (AssertionError. "resolved legacy source")))]
      (is (= :unresolved-definition (-> (planning/explain (a/application m) {:method :rmh}) :reasons first :reason))))))

(deftest local-function-escapes
  (let [escapes (fn [body]
                  (get-in (a/analyze-form
                           `(let [~'x (sample (d/beta 1 1) :id :x)]
                              (observe (d/bernoulli ~'x) 1 :id :y)
                              ~body))
                          [:sites 0 :escapes]))]
    (is (empty? (escapes '(letfn [(f [u] u)] x))))
    (is (empty? (escapes '(letfn [(f [x] x)] 1))))
    (is (empty? (escapes '(letfn [(f [] 'x)] 1))))
    (is (seq (escapes '(letfn [(f [u] x)] 1))))))

(deftest strictness-across-outputs
  (let [model (a/model [] (Math/abs (long (d/lgamma 2.0))))]
    (is (= :no-scoring-site (-> (c/automatic-graph model []) c/refusals first :reason))))
  (let [model (a/model []
                       (let [x (sample (d/normal 0.0 1.0) :id :x)]
                         (loop [i 0 v x]
                           (if (< i 1) (recur (inc i) (+ v 0.0))
                               (let [z (nth [0.1] (int v))]
                                 (observe (d/normal (if (pos? x) z 0.0) 1.0) 0.0 :id :y)
                                 z)))))
        theta (double-array [-3.0])
        {:keys [log-density result]} (planning/materialize (planning/plan (a/application model) :rmh {}))
        {:keys [score! size]} (c/compile-pointwise model)]
    (is (thrown? IndexOutOfBoundsException (log-density theta)))
    (is (thrown? IndexOutOfBoundsException (result theta)))
    (is (thrown? IndexOutOfBoundsException (score! theta (double-array size)))))
  (let [model (a/model [] (let [x (sample (d/normal 0 1) :id :x)] (nth [1] (int x))))
        score (:log-density (c/compile-density model))]
    (is (thrown? IndexOutOfBoundsException (score (double-array [3.0]))))
    (is (= (d/logpdf (d/normal 0 1) 0.0) (score (double-array [0.0]))))))

(deftest chunked-dependent-draws
  (let [model (a/model [n]
                       (let [v (sample (d/normal 0 1) :id :v)]
                         (loop [i 0]
                           (when (< i n)
                             (sample (d/normal (+ v i) 1.0) :id [:x i])
                             (recur (inc i))))
                         v))
        n 1000
        draw (:draw (c/compile-model model n))
        seeded #(random/with-stream* [2 3] :regression %)]
    (is (= (seeded (fn []
                     (let [v (d/draw (d/normal 0 1))]
                       (into [v] (map #(d/draw (d/normal (+ v %) 1.0)) (range n))))))
           (seeded #(vec (draw)))))))

(deftest wide-scoring-methods
  ;; A full 128-site chunk of this regression exceeded JVM method size.
  (let [names (mapv #(symbol (str "x" %)) (range 15))
        bindings (vec (mapcat (fn [x] [x `(sample (d/normal 0.0 1.0) :id ~(keyword x))]) names))
        mean (reduce (fn [v j] `(+ ~v (* ~(names j) (+ ~'i ~j)))) (first names) (range 1 15))
        model (binding [*ns* (the-ns 'org.replikativ.foerster.ir-test)]
                (eval `(a/model [] (let ~bindings
                                     (loop [~'i 0]
                                       (when (< ~'i 128)
                                         (observe (d/normal ~mean 1.0) 0.5 :id [:y ~'i])
                                         (recur (inc ~'i))))
                                     ~(first names)))))
        theta (double-array 15)
        {:keys [score! size]} (c/compile-pointwise model)
        scores (vec (score! theta (double-array size)))
        expected (concat (repeat 15 (d/logpdf (d/normal 0 1) 0.0))
                         (repeat 128 (d/logpdf (d/normal 0 1) 0.5)))]
    (is (= expected (drop 2 scores)))
    (is (= (reduce + 0.0 expected) ((:log-density (c/compile-density model)) theta)))))

(deftest preserve-law-validation-before-nested-sites
  (let [model (a/model []
                       (observe (d/normal 0 -1) (do (sample (d/normal 0 -2) :id :aux) 0.0) :id :y)
                       1)
        plan (planning/explain (a/application model) {:method :rmh})]
    (is (= :trace (:backend plan)))
    (is (= :nested-site-after-law (-> plan :reasons first :reason)))
    (is (= :nested-site-after-law
           (try (c/compile-model model)
                (catch clojure.lang.ExceptionInfo e (-> e ex-data :refusals first :reason)))))
    (is (= -1 (try (b/run-infer 12 model)
                   (catch clojure.lang.ExceptionInfo e (-> e ex-data :parameters :sigma)))))))

(deftest inspection-does-not-expand-definline
  (let [form '(clojure.core/definline probe [x] (throw (Exception. "inspection ran user code")))]
    (is (= :opaque-macro (first (ir/resolve-form *ns* [] form))))))
