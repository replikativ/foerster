(ns org.replikativ.foerster.incremental-baseline-test
  "The incremental baseline's shapes measure every column at a tiny size.
  Run explicitly with experiments and test on the classpath. The keyed
  shape is an ^:engine-v2-gap test: engine v2 currently refuses a savepoint
  in a computation body, and a `for-keyed` item is a computation whose
  sample sites are savepoints; whether that refusal is by design or a
  planned feature is an open engine decision."
  (:require [clojure.test :refer [deftest is testing]]
            [org.replikativ.foerster.incremental-baseline :as baseline]))

(def ^:private columns #{:case :shape :n :run :first :mid :last :param})

(defn- measured?
  "`measure` completed `case` in `shape` at six points: its trace held every
  point's two sites (`measure`'s address check), and the row has exactly the
  baseline's columns, each a time."
  [case shape expected]
  (let [row (baseline/measure case shape 6 1)]
    (is (= expected (set (keys row))))
    (is (every? #(and (number? %) (<= 0.0 %)) (vals (dissoc row :case :shape :n))))))

(deftest flat-and-items-measure-every-column
  (doseq [shape baseline/shapes]
    (testing (name shape)
      (measured? :regression shape columns)
      (measured? :mixture shape (cond-> columns (= :items shape) (conj :gibbs))))))

(deftest ^:engine-v2-gap the-keyed-shape-measures-like-flat-and-items
  (measured? :regression :keyed columns)
  (measured? :mixture :keyed (conj columns :gibbs)))
