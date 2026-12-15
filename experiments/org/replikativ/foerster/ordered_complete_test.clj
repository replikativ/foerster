(ns org.replikativ.foerster.ordered-complete-test
  (:require [clojure.test :refer [deftest is]]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [sample observe]]
            [org.replikativ.foerster.ordered.complete :as complete]
            [org.replikativ.foerster.ordered.dense :as dense]
            [org.replikativ.foerster.ordered.numeric :as numeric]
            [org.replikativ.foerster.ordered.score :as score]
            [org.replikativ.spindel.core :as sp]))

(def tree
  (a/model [ys]
           (let [m (sample (d/normal 0 1) :id :m)
                 u (sample (d/normal m 0.25) :id :u)
                 v (sample (d/normal u 2.0) :id :v)
                 w (sample (d/normal m 0.75) :id :w)]
             (loop [i 0]
               (when (< i (count ys))
                 (observe (d/cauchy (+ v w) 1.0) (nth ys i) :id [:y i])
                 (recur (inc i))))
             [m u v w])))

(deftest triangular-reconstruction
  (let [rng (java.util.Random. 353)
        draws (fn [n] (vec (repeatedly n #(.nextGaussian rng))))]
    (doseq [n [0 1 3 17 43]]
      (let [app (a/application tree (draws n))
            original (complete/plan app)
            {:keys [addresses inputs program decode segments noncentered]} (complete/plan app {:noncenter? true})]
        (is (= [:u :v :w] noncentered))
        (is (thrown? clojure.lang.ExceptionInfo (decode [0])))
        (dotimes [_ 20]
          (let [q (draws 4)
                xs (decode q)
                reference (score/joint (:program original) inputs (zipmap addresses xs))
                result (score/evaluate program inputs (zipmap addresses q))
                numerical (reduce + (map #(numeric/interpret % q) segments))]
            (is (= xs (:result result)))
            (is (< (abs (- (:joint result) reference (Math/log (* 0.25 2.0 0.75)))) 1e-10))
            (is (< (abs (- (:joint result) numerical)) 1e-10))))))))

(def unsupported
  [(a/model [] (let [x (sample (d/normal 0 1) :id :x)] [x x]))
   (a/model [] (let [x (sample (d/normal 0 1) :id :x)]
                 (when (> x 0) (observe (d/normal x 1) 1 :id :y)) [x]))
   (a/model [] (let [x (sample (d/normal 0 1) :id :x)]
                 (sp/await (sp/task 1)) [x]))
   (a/model [] (let [x (sample (d/normal 0 1) :id :x)]
                 (when true (sample (d/normal x 1) :id :y)) [x]))
   (a/model [] (let [x (sample (d/normal 0 1) :id :x)
                     y (sample (d/normal x -1) :id :y)] [x y]))])

(deftest no-partial-score
  (doseq [model unsupported]
    (is (thrown? clojure.lang.ExceptionInfo (complete/plan (a/application model) {:noncenter? true}))))
  (is (thrown? clojure.lang.ExceptionInfo (dense/prepare (a/application tree []) (constantly {}) {}))))

(defn gaussian [q]
  (let [x (aget ^doubles q 0)] [(* -0.5 x x) [(- x)]]))

(deftest reversible
  (doseq [steps [1 2 8 21]]
    (let [q (double-array [0.45]) p (double-array [1.5])
          integrate (fn [h] (#'dense/integrate! gaussian q p (second (gaussian q)) h steps))]
      (integrate 0.13)
      (integrate -0.13)
      (is (< (abs (- 0.45 (aget q 0))) 1e-12))
      (is (< (abs (- 1.5 (aget p 0))) 1e-12)))))

(deftest endpoint-ownership
  (let [calls (atom 0)
        plan {:addresses [:x] :value+grad #(do (swap! calls inc) (gaussian %)) :decode vec}
        opts {:burn 30 :draws 500 :steps 5 :eps 0.28 :seed 52}
        run (dense/chain plan [0.0] opts)]
    (is (= (inc (* 530 5)) @calls))
    (is (= run (dense/chain plan [0.0] opts)))
    (is (> (count (distinct (:draws run))) 450))
    (is (= (repeat 500 [0.0]) (:draws (dense/chain plan [0.0] (assoc opts :eps 100.0)))))
    (doseq [bad [[0 []] [##Inf [0]] [0 [##NaN]]]]
      (is (thrown? clojure.lang.ExceptionInfo (dense/chain (assoc plan :value+grad (constantly bad)) [0.0] opts))))
    (is (thrown? clojure.lang.ExceptionInfo (dense/chain plan [0.0] (assoc opts :steps 0))))))

(def shared-normal
  (a/model []
           (let [m (sample (d/normal 0 1) :id :m)
                 law (d/normal m 2.0)
                 v (sample law :id :v)]
             (observe law 1.0 :id :y)
             [m v])))

(def discarded-rate
  (a/model []
           (let [m (sample (d/normal 0 1) :id :m)
                 _ (d/poisson (Math/exp m))
                 v (sample (d/normal m 2.0) :id :v)]
             [m v])))

(deftest noncentering-preserves-shared-and-unrelated-constructors
  (let [{:keys [segments program]} (complete/plan (a/application shared-normal) {:noncenter? true})]
    (is (< (abs (- (score/joint program [] {:m 0.1 :v 0.3})
                   (numeric/interpret-series segments [0.1 0.3]))) 1.0e-10))
    (is (= :unused-constructor
           (try (complete/plan (a/application discarded-rate) {:noncenter? true})
                (catch clojure.lang.ExceptionInfo e (:reason (ex-data e))))))))
