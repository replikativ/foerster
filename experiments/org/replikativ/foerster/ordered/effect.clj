(ns org.replikativ.foerster.ordered.effect
  "Inspection of resolved, non-probabilistic task fragments. Neither a call
  nor an effect in this representation grants permission to execute it."
  (:require [org.replikativ.foerster.ordered.control :as control]
            [org.replikativ.foerster.ordered.language :as lang]))

(defn- instruction [op data args operand]
  (case op
    :effect [:effect data (mapv operand args)]
    :call [:call (first data) (mapv operand args)]
    :math [:call data (mapv operand args)]
    (throw (ex-info "Expected an ordinary task fragment" {:reason :domain-operation :op op}))))

(defn prepare [{:keys [params program]}]
  (lang/check! lang/ModelCore program)
  (let [external #(throw (ex-info "Unknown binding" {:reason :unbound :context %}))
        lower (control/normalizer external instruction)
        body (lower (zipmap params (map #(vector :arg %) (range))) program)]
    (lang/check! lang/EffectANF body)
    (control/verify! {:params params :body body} (fn [[_ _ args]] args) nil)))
