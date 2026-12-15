(ns org.replikativ.foerster.ordered-effect-test
  (:require [clojure.test :refer [deftest is]]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.analysis.ir :as ir]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [sample observe]]
            [org.replikativ.foerster.ordered.effect :as effect]
            [org.replikativ.foerster.ordered.plan :as plan]
            [org.replikativ.foerster.ordered.regions :as regions]
            [org.replikativ.spindel.core :as sp]))

(sp/defeffect read-input [[x] _] [:value x])

(defn- resolved [form]
  (ir/resolve-form (the-ns 'org.replikativ.foerster.ordered-effect-test) '[x] form))

(deftest ordered-task
  (let [p (resolved '(let [a (read-input (inc x))]
                       (if (pos? a) (read-input a) x)))
        [_ steps exit] (:body (effect/prepare {:params '[x] :program p}))]
    (is (= [[:bind 0 [:call 'clojure.core/inc [[:arg 0]]]]
            [:bind 1 [:effect `read-input [[:use 0]]]]
            [:bind 2 [:call 'clojure.core/pos? [[:use 1]]]]
            [:bind 4 [:branch [:use 2]
                      [:block [[:bind 3 [:effect `read-input [[:use 1]]]]] [:return [:use 3]]]
                      [:block [] [:return [:arg 0]]]]]]
           steps))
    (is (= [:return [:use 4]] exit)))
  (is (= :call (first (ir/resolve-form (the-ns 'org.replikativ.foerster.ordered-effect-test)
                                       '[read-input] '(read-input 2))))))

(deftest nested-effect-fences-control
  (doseq [[op model] [[:if (a/model [x] (if x (read-input x) x))]
                      [:loop (a/model [x] (loop [i x]
                                           (if (pos? i) (recur (dec i)) (read-input i))))]]]
    (let [[b :as entries] (:entries (plan/definition model))]
      (is (= 1 (count entries)))
      (is (= [:boundary op :effect-boundary `read-input]
             ((juxt :kind :op :reason :effect) b))))))

(deftest mixed-simulation
  (let [m (a/model []
                   (let [x (sample (d/normal 0 1) :id :x)
                         u (read-input x)
                         y (sample (d/normal u 1) :id :y)]
                     (observe (d/normal y 1) 1.0 :id :measurement)
                     y))
        app (a/application m)
        [left fence right] (regions/bind app)]
    (is (= [:numerical :boundary :ordinary] (mapv :kind [left fence right])))
    (is (= `read-input (:effect fence)))
    (is (= :missing-snapshot (:reason right)))
    (is (= [[:local 1 'u]] (:missing right)))
    (is (= [:numerical :boundary :numerical]
           (mapv :kind (regions/bind app {[:local 1 'u] 1.0}))))))

(defmacro macro-probe [& _] (throw (AssertionError. "Expanded a registered effect")))
(sp/register-effect! `macro-probe (fn [[x] _] [:value x]))

(deftest breakpoint-before-macro-expansion
  (is (= [:effect `macro-probe [[:ref 'x]]] (resolved '(macro-probe x)))))
