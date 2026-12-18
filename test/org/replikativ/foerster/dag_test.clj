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

(deftest sharing-survives-definition-and-affine-analysis
  (doseq [n [12 32 128]]
    (let [m (doubling n)
          g (a/graph-of m)
          expr (get-in g [:result :expr])
          plan (planning/explain (a/application m) {:method :rmh})]
      (is (= [0 (reduce *' 1 (repeat n 2))] (a/affine expr 0)))
      (is (identical? expr (get-in g [:sites 1 :dist :args 0 :expr])))
      (is (loop [e expr k n]
            (if (zero? k) (= {:site 0} e)
                (and (identical? (second e) (nth e 2)) (recur (second e) (dec k))))))
      (is (= :trace (:backend plan)))
      (is (= :expression-budget (-> plan :reasons first :reason)))
      (doseq [compile-fn [c/compile-model c/compile-density c/compile-pointwise]]
        (is (= ::c/not-static (try (compile-fn m) nil
                                   (catch clojure.lang.ExceptionInfo e (:type (ex-data e))))))))))

(deftest budget-counts-duplicate-work-only
  (let [x (list 'inc 'x)
        y (list '+ x x)]
    (is (false? (dag/excessive-expansion? [x (list 'inc 'x)] 0)))
    (is (false? (dag/excessive-expansion? [y y] 4)))
    (is (true? (dag/excessive-expansion? [y y] 3))))
  (let [m (doubling 5)
        {:keys [result]} (c/compile-model m)]
    (is (= 32.0 (result (double-array [1.0]))))))

(deftest quoted-data-and-metadata
  (let [x (with-meta '(inc 1) {:line 32})
        literal (eval (dag/literal {:a x :b [x]}))]
    (is (= {:a x :b [x]} literal))
    (is (= 32 (:line (meta (:a literal)))))
    (is (identical? (:a literal) (get-in literal [:b 0])))))

(deftest sharing-does-not-change-host-evaluation-order
  (let [m (a/model []
                   (let [x (sample (d/normal 0 1) :id :x)
                         y (inc x)]
                     [(+ 9223372036854775807 (long x) (nth [] (int x))) y y]))
        result (:result (c/compile-model m))]
    (is (thrown? ArithmeticException (result (double-array [1.0]))))))
