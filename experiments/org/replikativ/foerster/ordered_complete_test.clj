(ns org.replikativ.foerster.ordered-complete-test
  (:require [clojure.test :refer [deftest is]]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [sample observe]]
            [org.replikativ.foerster.ordered.complete :as complete]
            [org.replikativ.foerster.ordered.dense :as dense]
            [org.replikativ.foerster.ordered.numeric :as numeric]
            [org.replikativ.foerster.ordered.plan :as plan]
            [org.replikativ.foerster.ordered.result :as result]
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
  [(a/model [] (let [x (sample (d/normal 0 1) :id :x)] (d/normal x 1)))
   (a/model [] (let [x (sample (d/normal 0 1) :id :x)]
                 (when (> x 0) (observe (d/normal x 1) 1 :id :y)) [x]))
   (a/model [] (let [x (sample (d/normal 0 1) :id :x)]
                 (sp/await (sp/task 1)) [x]))
   (a/model [] (let [x (sample (d/normal 0 1) :id :x)]
                 (when (> x 0) (sample (d/normal x 1) :id :y)) [x]))
   (a/model [] (let [x (sample (d/normal 0 1) :id :x)]
                 (sample (d/normal x 1) :id [:site x]) x))
   (a/model [] (let [x (sample (d/normal 0 1) :id :x)]
                 (sample (d/normal x 1) :id :x) x))
   (a/model [] (let [x (sample (d/normal 0 1) :id :x)]
                 (nth [x] 2) false))
   (a/model [] (let [x (sample (d/normal 0 1) :id :x)]
                 (sample (d/log-normal x 1) :id :constrained) nil))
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

(def structured
  (a/model [n]
           (let [parent (sample (d/normal 0 1) :id :p)
                 xs (loop [i 0 xs []]
                      (if (< i n)
                        (recur (inc i) (conj xs (sample (d/normal parent 1) :id [:x i])))
                        xs))
                 child (sample (d/normal parent 2.0) :id :c)
                 shifted (+ child 2.0)]
             [child xs [shifted parent child false nil] (* shifted shifted) (Math/sin child)])))

(deftest retained-result-and-coordinate-layout
  (doseq [n [0 1 7] nc [false true]]
    (let [{:keys [addresses inputs decode result program noncentered]}
          (complete/plan (a/application structured n) {:noncenter? nc})
          q (mapv #(+ 0.5 %) (range (+ 2 n)))
          xs (decode (double-array q))]
      (is (= (into [:p] (concat (map #(vector :x %) (range n)) [:c])) addresses))
      (is (= (if nc [:c] []) noncentered))
      (is (= (if nc (+ 0.5 (* 2.0 (peek q))) (peek q)) (peek xs)))
      (is (= (:result (score/evaluate program inputs (zipmap addresses q))) (result xs)))
      (is (= (peek xs) (first (result xs))))
      (is (thrown? clojure.lang.ExceptionInfo (result [])))
      (is (thrown? clojure.lang.ExceptionInfo (decode (assoc q 0 ##NaN)))))))

(def recurrence
  (a/model [n]
           (let [x (sample (d/normal 0 1) :id :x)]
             (loop [i 0 y x]
               (if (< i n) (recur (inc i) (+ y y)) [y y (- x)])))))

(deftest shared-result-work
  (let [{:keys [result]} (complete/plan (a/application recurrence 100))]
    (is (= [(Math/pow 2.0 100.0) (Math/pow 2.0 100.0) -1.0] (result [1.0])))
    (is (= Long/MIN_VALUE (Double/doubleToRawLongBits (last (result [0.0])))))
    (is (zero? (Double/doubleToRawLongBits (last (result [-0.0])))))))

(def constant-return
  (a/model [v] (sample (d/normal 0 1) :id :x) v))

(deftest only-materialize-retained-draws
  (doseq [x [nil false 1 [:ok 2]]]
    (let [plan (dense/prepare (a/application constant-return x)
                              (fn [_] {:addresses [:x] :value+grad gaussian}) {})
          calls (atom 0)
          project (:result plan)
          run (dense/chain (assoc plan :result #(do (swap! calls inc) (project %)))
                           [0.0] {:seed 52 :burn 4 :draws 7 :steps 3 :eps 100.0})]
      (is (= 7 @calls))
      (is (= (repeat 7 x) (:draws run))))))

(def nested-products
  (a/model [n]
           (let [x (sample (d/normal 0 1) :id :x)]
             (loop [i 0 v x]
               (if (< i n) (recur (inc i) [v v]) v)))))

(deftest preserve-product-sharing
  (let [project (:result (complete/plan (a/application nested-products 80)))
        v (project [3.0])]
    (is (identical? (first v) (second v)))
    (is (= 3.0 (nth (iterate first v) 80)))))

(deftest malformed-result-plans
  (doseq [[nodes root] [[[] [:coordinate 1]]
                        [[] [:ref 0]]
                        [[[:vector [[:ref 0]]]] [:ref 0]]
                        [[['clojure.core/println [[:coordinate 0]]]] [:ref 0]]
                        [[['clojure.core/+ [[:coordinate 0]]]] [:ref 0]]
                        [[[:vector []] ['clojure.core/- [[:ref 0]]]] [:ref 1]]]]
    (is (thrown? clojure.lang.ExceptionInfo (result/projector 1 nodes root)))))

(def variable-layout
  (a/model [n]
           (loop [i 0 last-x nil]
             (if (< i n)
               (recur (inc i) (sample (d/cauchy 0 1) :id [:site i]))
               last-x))))

(deftest layout-belongs-to-binding
  (is (thrown? clojure.lang.ExceptionInfo (complete/plan (a/application variable-layout 0))))
  (doseq [n [1 5 2]]
    (let [{:keys [addresses result]} (complete/plan (a/application variable-layout n))]
      (is (= n (count addresses)))
      (is (= (double (dec n)) (result (mapv double (range n))))))))

(def ragged
  (a/model [lengths]
           (let [m (sample (d/normal 0 1) :id :m)]
             (loop [i 0 rows []]
               (if (< i (count lengths))
                 (let [n (nth lengths i)
                       row (loop [j 0 xs []]
                             (if (< j n)
                               (recur (inc j) (conj xs (sample (d/normal m 1) :id [:cell i j])))
                               xs))]
                   (recur (inc i) (conj rows row)))
                 [rows m])))))

(deftest rebinding-nested-samples
  (let [source (plan/prepare (a/application ragged []))
        bind #(complete/plan (plan/rebind source (a/application ragged %)))
        p (bind [0 2 1])
        q (bind [1 0 2])
        xs [0.0 1.0 2.0 3.0]]
    (is (= [:m [:cell 0 0] [:cell 2 0] [:cell 2 1]] (:addresses q)))
    (is (= [[[1.0] [] [2.0 3.0]] 0.0] ((:result q) xs)))
    (is (= [:m [:cell 1 0] [:cell 1 1] [:cell 2 0]] (:addresses p)))
    (is (= [[[] [1.0 2.0] [3.0]] 0.0] ((:result p) xs)))
    (is (= [[] 0.0] ((:result (complete/plan source)) [0.0])))))
