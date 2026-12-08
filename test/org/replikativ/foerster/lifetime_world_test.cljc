(ns org.replikativ.foerster.lifetime-world-test
  (:require #?(:clj [clojure.test :refer [deftest is]]
               :cljs [cljs.test :refer-macros [deftest is]])
            [org.replikativ.spindel.core :as spindel]
            [org.replikativ.foerster.runtime.execution :as execution]
            [org.replikativ.foerster.runtime.lifetime :as lt]))

(deftest a-shared-options-map-creates-a-world-on-both-hosts
  ;; options shared between hosts may carry a JVM executor; JS schedules a
  ;; world's work itself and ignores it
  (let [executor #?(:clj (execution/synchronous-executor) :cljs :a-jvm-executor)
        w (lt/world nil {:executor executor})]
    (is (some? w))
    (spindel/release-world! w)))
