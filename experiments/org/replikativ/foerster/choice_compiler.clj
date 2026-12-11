(ns org.replikativ.foerster.choice-compiler
  "Prepare literal choice option keys using Spindel's resolved effect sites."
  (:require [org.replikativ.foerster.core]
            [org.replikativ.foerster.effects :as effects]
            [org.replikativ.spindel.compiler :as compiler]
            [org.replikativ.spindel.core :as spindel]
            [org.replikativ.spindel.trace :as trace]))

(defn prepare-region [site]
  (let [prepared (effects/prepare-choice site)]
    (cond-> prepared
      (::effects/inline-observation? prepared) (assoc ::compiler/statement-offer true))))

(defn install!
  "Install preparation alongside the regular probabilistic effect handlers."
  ([] (install! prepare-region))
  ([prepare]
   (effects/install-inline-observations! #'trace/inline-op)
   (doseq [namespace ["org.replikativ.foerster.effects" "org.replikativ.foerster.core"]]
     (spindel/register-effect! (symbol namespace "observe")
                               (get effects/handlers 'observe) effects/offer-observation)
     (doseq [effect (keys effects/choice-required-args)]
       (compiler/register-effect-preparer! (symbol namespace (name effect)) prepare)))))
