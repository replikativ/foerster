(ns org.replikativ.foerster.ordered.regions
  "Discover local score programs without running or rewriting a mixed task.
  These are partial scores. Only the original trace owns replay and acceptance."
  (:require [org.replikativ.foerster.ordered.plan :as plan]
            [org.replikativ.foerster.ordered.residual :as residual]))

(defn- candidate [{:keys [score] :as entry}]
  (case (:kind entry)
    :candidate {:kind :candidate :score @score}
    :ordinary (select-keys entry [:kind :reason])
    entry))

(defn discover [model]
  (mapv candidate (:entries (plan/definition model))))

(defn bind
  "Specialize candidates independently. A caller may supply snapshots keyed
  by [:local id name]. Never re-run a prefix to fill in a missing local."
  ([application] (bind application {}))
  ([application snapshots]
   (let [[{:keys [entries]} args] (plan/parts application)]
     (mapv
      (fn [{:keys [kind score] :as entry}]
        (if (= :candidate kind)
          (let [slots (:params score)
                missing (filterv #(and (= :local (first %)) (not (contains? snapshots %))) slots)]
            (if (seq missing)
              (assoc entry :kind :ordinary :reason :missing-snapshot :missing missing)
              (let [inputs (mapv (fn [[k i :as slot]] (if (= k :arg) (args i) (snapshots slot))) slots)]
                (try
                  (assoc entry :kind :numerical :segments (residual/specialize score inputs 100000))
                  (catch clojure.lang.ExceptionInfo e
                    (assoc entry :kind :ordinary :reason (or (:reason (ex-data e)) :unsupported)))
                  (catch ClassCastException _ (assoc entry :kind :ordinary :reason :operand-type))
                  (catch IllegalArgumentException _ (assoc entry :kind :ordinary :reason :invalid-argument))
                  (catch ArithmeticException _ (assoc entry :kind :ordinary :reason :arithmetic))
                  (catch IndexOutOfBoundsException _ (assoc entry :kind :ordinary :reason :bounds))))))
          entry))
      (map candidate entries)))))
