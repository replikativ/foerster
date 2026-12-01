(ns org.replikativ.foerster.incremental-baseline-test
  "The incremental baseline's shapes measure every column at a tiny size.
  Run explicitly with experiments and test on the classpath."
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

(deftest every-shape-measures-every-column
  (doseq [shape baseline/shapes]
    (testing (name shape)
      (measured? :regression shape columns)
      (measured? :mixture shape (cond-> columns (not= :flat shape) (conj :gibbs))))))
