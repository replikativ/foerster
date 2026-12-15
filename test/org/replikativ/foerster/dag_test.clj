(ns org.replikativ.foerster.dag-test
  (:require [clojure.test :refer [deftest is]]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.analysis.dag :as dag]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [sample observe]]
            [org.replikativ.foerster.inference.compiled :as c]
            [org.replikativ.foerster.inference.planning :as planning]))

(defn- doubling [n]
  (let [v #(symbol (str "v" %))
        pairs (mapcat (fn [i] [(v i) (list '+ (v (dec i)) (v (dec i)))]) (range 1 (inc n)))
        bindings (into '[v0 (sample (d/normal 0.0 1.0) :id :x)] pairs)
        obs (list 'observe (list 'd/normal (v n) 1.0) 1.0 :id :y)]
    (binding [*ns* (the-ns 'org.replikativ.foerster.dag-test)]
      (eval (list 'a/model [] (list 'let bindings obs (v n)))))))

(deftest sharing-survives-definition-and-code-generation
  (doseq [n [12 32 128]]
    (let [m (doubling n)
          g (a/graph-of m)
          expr (get-in g [:result :expr])
          emitted (dag/code expr identity)
          plan (planning/plan (a/application m) :rmh {})
          {:keys [log-density result]} (planning/materialize plan)
          {:keys [size score!]} (c/compile-pointwise m)
          x (double-array [(Math/pow 2.0 (- n))])
          prior (d/logpdf (d/normal 0.0 1.0) (aget x 0))
          obs (d/logpdf (d/normal 1.0 1.0) 1.0)]
      (is (= :compiled (:backend plan)))
      (is (= [0 (reduce *' 1 (repeat n 2))] (a/affine expr 0)))
      (is (identical? expr (get-in g [:sites 1 :dist :args 0 :expr])))
      (is (loop [e expr k n]
            (if (zero? k) (= {:site 0} e)
                (and (identical? (second e) (nth e 2)) (recur (second e) (dec k))))))
      (is (= n (count (filter #{'clojure.core/+} (tree-seq coll? seq emitted)))))
      (is (= 1.0 (result x)))
      (is (= (+ prior obs) (log-density x)))
      (is (= [prior obs prior obs] (vec (score! x (double-array size))))))))

(deftest sharing-across-unrolled-carries
  (let [m (a/model [n]
                   (let [x (sample (d/normal 0.0 1.0) :id :x)]
                     (loop [i 0 v 0.0]
                       (if (< i n) (recur (inc i) (if (zero? i) x (+ v v))) v))))
        {:keys [result]} (c/compile-model m 33)]
    (is (= (Math/pow 2.0 32.0) (result (double-array [1.0]))))))

(deftest only-binding-identity-permits-reuse
  (let [m (a/model []
                   (let [x (sample (d/normal 0.0 1.0) :id :x)
                         a (d/lgamma x)
                         b (d/lgamma x)]
                     [a a b]))
        result (:result (c/compile-model m))
        calls (atom 0)]
    (with-redefs [d/lgamma (fn [_] (swap! calls inc))]
      (is (= [1 1 2] (result (double-array [1.0])))))))

(deftest preserve-conditional-and-eager-evaluation
  (let [m (a/model []
                   (let [x (sample (d/normal 0.0 1.0) :id :x)]
                     (if (neg? x)
                       (let [y (nth [1] (int x))] (+ y y))
                       (+ x x))))
        result (:result (c/compile-model m))]
    (is (= 6.0 (result (double-array [3.0]))))
    (is (thrown? IndexOutOfBoundsException (result (double-array [-1.0])))))
  (let [a (list 'nth [] 2)
        expr (list '+ (list '/ 1 0) a a)]
    (is (thrown? ArithmeticException (eval (dag/code expr identity))))))

(deftest code-never-traverses-quoted-data
  (let [data (lazy-seq (throw (AssertionError. "unexpected realization")))
        expr (list 'quote data)]
    (is (nil? (dag/first-overflow [[:root expr]] 1)))
    (is (identical? expr (dag/code expr identity)))))

(deftest quoted-data-and-metadata
  (let [x (with-meta '(inc 1) {:line 32})
        literal (eval (dag/literal {:a x :b [x]}))]
    (is (= {:a x :b [x]} literal))
    (is (= 32 (:line (meta (:a literal)))))
    (is (identical? (:a literal) (get-in literal [:b 0])))
    (is (= [x x] (eval (dag/code [(list 'quote x) (list 'quote x)] identity))))))

(deftest scoring-a-shared-parameter
  (let [m (a/model []
                   (let [x (sample (d/normal 0.0 1.0) :id :x)
                         mu (d/lgamma x)]
                     (observe (d/normal mu 1.0) 0.0 :id :a)
                     (observe (d/normal mu 1.0) 0.0 :id :b)
                     x))
        density (:log-density (c/compile-density m))
        {:keys [score! size]} (c/compile-pointwise m)
        calls (atom 0)
        x (double-array [1.0])]
    (with-redefs [d/lgamma (fn [_] (swap! calls inc) 0.0)]
      (density x)
      (is (= 1 @calls))
      (score! x (double-array size))
      (is (= 2 @calls)))))

(deftest conditional-expansion-is-bounded
  (let [m (a/model [n]
                   (let [x (sample (d/normal 0.0 1.0) :id :x)]
                     (loop [i 0 v 0.0]
                       (if (< i n)
                         (recur (inc i) (if (zero? i) x (if (pos? x) (+ v 1.0) (- v 1.0))))
                         v))))
        opts {:method :rmh}
        explanation (planning/explain (a/application m 32) opts)]
    (is (= :trace (:backend explanation)))
    (is (= :expression-budget (-> explanation :reasons first :reason)))
    (is (= 4.0 ((:result (c/compile-model m 4)) (double-array [1.0]))))))

(deftest shared-budget-matches-independent-checks
  (let [a (list 'inc 'x)
        b (list 'inc a)
        c (list 'inc b)
        d (list 'if a c c)
        roots [a b c d (list 'inc 'y) (list '+ a a) [a b] [c d]]]
    (doseq [n (range 1 13)
            start (range (count roots))]
      (let [pairs (map-indexed vector (drop start roots))]
        (is (= (some #(dag/first-overflow [%] n) pairs)
               (dag/first-overflow pairs n)))))
    (is (nil? (dag/first-overflow [[0 b] [1 (list 'inc 'y)]] 2)))
    (is (= 1 (dag/first-overflow [[0 b] [1 c]] 2)))
    (is (= :branch (dag/first-overflow [[:branch d]] 7)))))
