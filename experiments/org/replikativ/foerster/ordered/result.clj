(ns org.replikativ.foerster.ordered.result
  "Retained results are a DAG of scalar calls and immutable vectors.
  Only reachable nodes occupy slots or execute per draw."
  (:require [org.replikativ.foerster.runtime.region :as region]))

(defn- check [ok]
  (when-not ok (throw (ex-info "Invalid retained result" {:reason :invalid-result}))))

(defn- operation [op n]
  ;; Scalar operations have at least one active double operand. Preserve
  ;; unary negation (including signed zero) independently of score algebra.
  (case [op n]
    [java.lang.Math/exp 1] #(Math/exp (double %))
    [java.lang.Math/sin 1] #(Math/sin (double %))
    [java.lang.Math/cos 1] #(Math/cos (double %))
    [java.lang.Math/tanh 1] #(Math/tanh (double %))
    [clojure.core/- 1] #(- (double %))
    [clojure.core/- 2] -
    [clojure.core/+ 2] +
    [clojure.core/* 2] *
    [clojure.core// 2] /
    (check false)))

(defn projector [dimension nodes root]
  (let [live (volatile! #{})
        verify (fn [[tag x :as term] limit scalar?]
                 (check (and (vector? term) (= 2 (count term))))
                 (case tag
                   :constant (check (if scalar? (and (region/inert? x) (number? x)) (region/inert? x)))
                   :coordinate (check (and (nat-int? x) (< x dimension)))
                   :ref (do (check (and (nat-int? x) (< x limit)
                                        (or (not scalar?) (not= :vector (first (nodes x))))))
                            (vswap! live conj x))
                   (check false)))]
    (verify root (count nodes) false)
    (doseq [i (range (dec (count nodes)) -1 -1) :when (@live i)]
      (let [[op args] (nodes i)]
        (doseq [arg args] (verify arg i (not= :vector op)))))
    (let [ids (vec (sort @live))
          slots (zipmap ids (range))
          read-term (fn [[tag x]]
                      (case tag
                        :constant (fn [_ _] x)
                        :coordinate (fn [xs _] (nth xs x))
                        :ref (let [i (slots x)] (fn [_ ^objects vs] (aget vs i)))))
          step (fn [id]
                 (let [[op args] (nodes id)
                       fs (mapv read-term args)]
                   (if (= op :vector)
                     (fn [xs vs] (mapv #(% xs vs) fs))
                     (let [f (operation op (count fs))
                           [a b] fs]
                       (if b
                         (fn [xs vs] (f (a xs vs) (b xs vs)))
                         (fn [xs vs] (f (a xs vs))))))))
          steps (mapv step ids)
          finish (read-term root)]
      (fn [xs]
        (check (= dimension (count xs)))
        (let [vs (when (seq steps) (object-array (count steps)))]
          (dotimes [i (count steps)] (aset ^objects vs i ((steps i) xs vs)))
          (finish xs vs))))))
