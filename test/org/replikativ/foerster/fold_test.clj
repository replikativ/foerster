(ns org.replikativ.foerster.fold-test
  (:require [clojure.test :refer [deftest is]]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.analysis.fold :as fold]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [sample observe]]
            [org.replikativ.foerster.inference.compiled :as c]
            [org.replikativ.foerster.inference.planning :as planning]))

(deftest inspection-never-invokes-a-model-var
  (let [calls (atom [])
        gamma d/lgamma
        form '(a/model [] (let [x (sample (d/normal (d/lgamma 2.0) 1.0) :id :x)] x))
        model (binding [*ns* (the-ns 'org.replikativ.foerster.fold-test)]
                (with-redefs [d/lgamma (fn [_] (swap! calls conj :gamma))
                              d/normal (fn [& _] (swap! calls conj :normal))]
                  (eval form)))
        app (a/application model)
        opts {:method :rmh}
        plan (planning/plan app :rmh opts)]
    (is (= :compiled (:backend plan)))
    (with-redefs [d/lgamma (fn [x] (swap! calls conj :gamma) (gamma x))]
      (is (= :trace (:backend (infer/explain-inference app opts))))
      (is (= :replaced-function (-> (infer/explain-inference app opts) :reasons first :reason)))
      (a/specialize model)
      (let [density (:log-density (planning/materialize plan))]
        (is (empty? @calls))
        (is (= (d/logpdf (d/normal 0.0 1.0) 0.5) (density (double-array [0.5]))))
        (is (= [:gamma] @calls))))))

(deftest static-inspection-preserves-calls-that-are-not-intrinsics
  (let [model (a/model []
                       (let [x (sample (d/normal 0.0 1.0) :id :x)
                             law (d/normal 0.0 1.0)]
                         (observe law 0.0 :id :y)
                         x))]
    (with-redefs [d/normal (fn [& _] (throw (AssertionError. "unexpected constructor")))]
      (is (map? (a/specialize model)))
      (is (fn? (:log-density (c/compile-density model))))))
  (let [calls (atom 0)
        xs (reify clojure.lang.Counted (count [_] (swap! calls inc)))
        model (a/model [data] (count data))]
    (is (= '(clojure.core/count data) (get-in (a/specialize model xs) [:result :expr])))
    (is (zero? @calls))))

(deftest constant-outcomes
  (is (= [nil] (fold/evaluate 'clojure.core/nth [[nil] 0])))
  (is (= [false] (fold/evaluate 'clojure.core/< [1 0])))
  (is (= ::fold/failed (fold/evaluate 'clojure.core/nth [[] 1])))
  (is (nil? (fold/evaluate 'clojure.core/inc [1 2])))
  (is (nil? (fold/evaluate 'org.replikativ.foerster.dist/lgamma [1.0])))
  (is (fold/math-call? 'java.lang.Math/exp 1))
  (is (not (fold/math-call? 'Math/exp 2)))
  (is (not (fold/math-call? 'Math/random 0))))

(deftest preserve-host-overload
  (let [model (a/model [] (let [z (Math/abs (int -2147483648))
                                x (sample (d/normal z 1) :id :x)] z))
        {:keys [result log-density]} (c/compile-model model)
        theta (double-array [-2147483648.0])]
    (is (= -2147483648 (result theta)))
    (is (= (d/logpdf (d/normal -2147483648 1) -2147483648.0) (log-density theta)))))

(deftest representation-sensitive-folds
  (doseq [m [(a/model [] (let [z (Math/atan2 (max 0.0 -0.0) -1.0)]
                           (sample (d/normal z 1) :id :x)))
             (a/model [] (let [z (Math/atan2 (- -0.0 0) -1.0)]
                           (sample (d/normal z 1) :id :x)))
             (a/model [] (let [n (double ##NaN) z (if (= n n) 2.0 3.0)]
                           (sample (d/normal z 1) :id :x)))]]
    (is (= :ambiguous-constant (-> (planning/explain (a/application m) {:method :rmh}) :reasons first :reason)))
    (is (thrown? clojure.lang.ExceptionInfo (c/compile-model m)))))
