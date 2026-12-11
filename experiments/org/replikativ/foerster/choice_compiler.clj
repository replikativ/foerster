(ns org.replikativ.foerster.choice-compiler
  "Prepare literal choice option keys using Spindel's resolved effect sites."
  (:require [org.replikativ.foerster.effects :as effects]
            [org.replikativ.spindel.compiler :as compiler]))

(defn prepare-region [site]
  (let [prepared (effects/prepare-choice site)]
    (cond-> prepared
      (::effects/inline-observation? prepared) (assoc ::compiler/statement-offer true))))

(defn install!
  "Install preparation alongside the regular probabilistic effect handlers."
  ([] (install! prepare-region))
  ([prepare]
   (doseq [namespace ["org.replikativ.foerster.effects" "org.replikativ.foerster.core"]
           effect (keys effects/choice-required-args)]
     (compiler/register-effect-preparer! (symbol namespace (name effect)) prepare))))
