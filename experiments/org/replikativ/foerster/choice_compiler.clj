(ns org.replikativ.foerster.choice-compiler
  "Prepare literal choice option keys using Spindel's resolved effect sites."
  (:require [org.replikativ.foerster.core]
            [org.replikativ.foerster.effects :as effects]
            [org.replikativ.spindel.compiler :as compiler]
            [org.replikativ.spindel.trace :as trace]))

(defn install!
  "Install preparation alongside the regular probabilistic effect handlers."
  ([] (install! effects/prepare-choice))
  ([prepare]
   (effects/install-inline-observations! #'trace/prepared-op)
   (doseq [namespace ["org.replikativ.foerster.effects" "org.replikativ.foerster.core"]
           effect (keys effects/choice-required-args)]
     (compiler/register-effect-preparer! (symbol namespace (name effect)) prepare))))
