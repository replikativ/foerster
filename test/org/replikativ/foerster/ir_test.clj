(ns org.replikativ.foerster.ir-test
  (:require [clojure.test :refer [deftest is]]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.analysis.ir :as ir]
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
