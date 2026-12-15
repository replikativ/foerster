(ns org.replikativ.foerster.ordered-plan-test
  (:require [clojure.test :refer [deftest is]]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.analysis.ir :as ir]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [sample observe]]
            [org.replikativ.foerster.inference.compiled :as c]
            [org.replikativ.foerster.ordered.anf :as anf]
            [org.replikativ.foerster.ordered.complete :as complete]
            [org.replikativ.foerster.ordered.force :as force]
            [org.replikativ.foerster.ordered.interpreter :as interpreter]
            [org.replikativ.foerster.ordered.joint :as joint]
            [org.replikativ.foerster.ordered.numeric :as numeric]
            [org.replikativ.foerster.ordered.plan :as plan]
            [org.replikativ.foerster.ordered.regions :as regions]
            [org.replikativ.foerster.ordered.score :as score]
            [org.replikativ.spindel.core :as sp]))

(def reordered
  (a/model [ys unused mu]
           (let [m (sample (d/normal mu 1.0) :id :m)
                 x (sample (d/normal m 0.5) :id :x)]
             (loop [i 0]
               (when (< i (count ys))
                 (observe (d/normal x 1) (nth ys i) :id [:y i])
                 (recur (inc i))))
             [m x])))

(defn- refused [f]
  (try (f) nil (catch clojure.lang.ExceptionInfo e (or (:reason (ex-data e)) (:type (ex-data e))))))

(deftest definition-ownership
  (let [calls (atom 0)
        wrapper (with-meta (fn [& _] (swap! calls inc)) (meta reordered))
        app (a/application reordered [] 0 1.0)
        p (plan/prepare app)]
    (is (= ::a/invalid-model (refused #(anf/prepare wrapper))))
    (is (= ::a/invalid-model (refused #(regions/discover wrapper))))
    (is (= :opaque-factory (refused #(plan/prepare wrapper))))
    (is (= :different-model (refused #(plan/rebind p (a/application (a/model [] 1))))))
    (is (zero? @calls))))

(deftest one-structural-pass
  (let [definition plan/definition lower score/lower
        definitions (atom 0) scores (atom 0)]
    (with-redefs [ir/resolve-form (fn [& _] (throw (AssertionError. "Re-expanded a model")))
                  plan/definition (fn [m] (swap! definitions inc) (definition m))
                  score/lower (fn [m & [elim]] (swap! scores inc) (lower m elim))]
      (let [p (plan/prepare (a/application reordered [1.0] 42 2.5))
            q (plan/rebind p (a/application reordered [] 23 -1.0))]
        (is (identical? p (plan/prepare p)))
        (is (= [[:m :x]] (joint/groups p) (:groups (plan/explain q))))
        (is (zero? @scores))
        (let [before (complete/plan p)
              after (complete/plan q)]
          (is (= [2.5 [1.0]] (:inputs before)))
          (is (= [-1.0 []] (:inputs after)))
          (is (= [1 1 1] (mapv :size (:segments before))))
          (is (= [1 1] (mapv :size (:segments after))))
          (is (identical? (:program before) (:program after)))
          (is (identical? (:program before) (:score (first (regions/bind p)))))
          (is (= [1 1] [@definitions @scores])))))))

(deftest compare-ordered-and-jvm
  (let [p (plan/prepare (a/application reordered [] nil 0.0))
        direct (anf/prepare reordered)
        random (java.util.Random. 137)]
    (doseq [n [0 1 3 32]]
      (let [args [(vec (repeatedly n #(.nextGaussian random))) false (.nextGaussian random)]
            prepared (plan/rebind p (apply a/application reordered args))
            {:keys [program inputs segments addresses]} (complete/plan prepared)
            jvm (apply c/compile-model reordered args)]
        (is (= addresses (:addresses jvm)))
        (dotimes [_ 15]
          (let [q [(.nextGaussian random) (.nextGaussian random)]
                supplied (zipmap addresses q)
                reference (interpreter/run direct args {:choices supplied})
                result (score/evaluate program inputs supplied)]
            (is (= q (:result result) (:result reference) ((:result jvm) (double-array q))))
            (is (= (:events result) (mapv #(dissoc % :law) (:events reference))))
            (is (< (abs (- (:joint reference) ((:log-density jvm) (double-array q)))) 1e-10))
            (is (< (abs (- (:joint reference) (reduce + (map #(numeric/interpret % q) segments)))) 1e-10))))))))

(def mixed
  (a/model [counter]
           (let [x (sample (d/normal 0 1) :id :x)]
             (sp/await (sp/task (swap! counter inc)))
             [x])))

(def nested-only
  (a/model [active]
           (if active (sample (d/normal 0 1) :id :x) false)))

(deftest coverage-is-distinct-from-coordinate-layout
  (let [counter (atom 0)
        p (plan/prepare (a/application mixed counter))]
    (is (= [:numerical :boundary :ordinary] (mapv :kind (regions/bind p))))
    (is (= [] (:sources (force/plan p :x))))
    (is (= :incomplete-definition (refused #(complete/plan p))))
    (is (zero? @counter)))
  (let [p (plan/prepare (a/application nested-only true))
        [entry args] (plan/whole p)]
    (is (= [] (joint/groups p)))
    (is (= 2.0 (:result (score/evaluate @(:score entry) args {:x 2.0}))))
    (is (= :result-layout (refused #(complete/plan p)))))
  (let [p (plan/prepare (a/application reordered [] (atom 0) 1.0))]
    (is (= :numerical (:kind (first (regions/bind p)))))
    (is (= :opaque-input (refused #(complete/plan p))))))

(def elementary
  (a/model [v] (let [x (sample (d/normal 0 1) :id :x)]
                 (observe (d/normal (Math/exp x) 2.0) v :id :y)
                 (java.lang.Math/pow x 2.0))))
(def overloaded (a/model [x] (Math/abs x)))
(def random-call (a/model [] (Math/random)))

(deftest static-method-contract
  (let [p (plan/prepare (a/application elementary 1.25))
        [entry inputs] (plan/whole p)
        compiled (c/compile-model elementary 1.25)]
    (doseq [x [-2.0 0.0 1.0]]
      (let [evaluated (score/evaluate @(:score entry) inputs {:x x})]
        (is (= (* x x) (:result evaluated)))
        (is (= (:joint evaluated) ((:log-density compiled) (double-array [x])))))))
  (doseq [app [(a/application overloaded 2) (a/application random-call)]]
    (is (= :incomplete-definition (refused #(plan/whole app)))))
  (is (= :unsupported-call
         (refused #(anf/verify! {:params [] :body [:block [[:bind 0 [:call 'java.lang.Math/exp []]]]
                                                   [:return [:use 0]]]})))))

(deftest static-method-resolution
  (is (= [:math 'java.lang.Math/exp [[:literal 1.0]]]
         (ir/resolve-form *ns* [] '(Math/exp 1.0))))
  (is (= :call (first (ir/resolve-form *ns* [] '(Math/random)))))
  (is (= :call (first (ir/resolve-form *ns* ['Math/exp] '(Math/exp 1.0))))))
