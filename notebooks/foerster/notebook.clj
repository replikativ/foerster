(ns foerster.notebook
  (:refer-clojure :exclude [run!])
  (:require [org.replikativ.foerster.runtime.async :as async]
            [org.replikativ.spindel.v2.core :as sp]))

(defn value! [handle]
  (let [result (sp/value handle 180000 ::timeout)]
    (when (= ::timeout result)
      (throw (ex-info "Notebook task exceeded its deadline" {})))
    result))

(defn release! [world]
  (sp/release-world! world)
  (when-not (sp/await-complete world 10000 false)
    (throw (ex-info "Notebook world did not complete after release" {}))))

(defn run!
  "Create an owned world, evaluate a task or CPS operation, and join release."
  [make]
  (let [world (sp/world)]
    (try
      (binding [sp/*world* world]
        (value! (async/as-task (make))))
      (finally (release! world)))))
