(ns org.replikativ.foerster.early-cancel
  "Stress probe: every particle method and MH, under :fresh and :fork,
  cancelled 0-5 ms after it starts while eight threads keep every core
  busy, must join. The interleavings it finds are rare (a release landing
  between a run's task creation and its end watch, delivered
  synchronously inside the driver's trampoline), so it needs many
  attempts under load. Not part of the suite.

    clojure -M:early-cancel [rounds [join-timeout-ms]]

  Defaults: 40 rounds (720 attempts over the 9 methods and 2 policies),
  15000 ms. Exits 0 when every attempt joined, 1 otherwise; every attempt
  is bounded by the join timeout."
  (:require [org.replikativ.foerster.cancellation-test :as ct]
            [org.replikativ.foerster.runtime.async :refer [await-op]]
            [org.replikativ.spindel.core :as spindel :refer [task]]))

(defn- attempt
  "Whether `method` under `policy`, cancelled `delay-ms` after it started,
  joined within `timeout-ms`."
  [method policy delay-ms timeout-ms]
  (let [caller (spindel/world)
        run (get @#'ct/particle-methods method)
        t (binding [spindel/*world* caller]
            (task (await-op (run (@#'ct/model (atom 0)) {:world-policy policy}))))]
    (when (pos? delay-ms) (Thread/sleep (long delay-ms)))
    (spindel/cancel-task! t)
    (let [joined? (true? (spindel/await-joined t timeout-ms false))]
      (when joined? (spindel/release-world! caller))
      joined?)))

(defn -main [& [rounds timeout-ms]]
  (let [rounds (if rounds (parse-long rounds) 40)
        timeout-ms (if timeout-ms (parse-long timeout-ms) 15000)
        stop (atom false)
        busy (doall (for [_ (range 8)]
                      (future (loop [x 0] (when-not @stop (recur (unchecked-inc x)))))))
        delays [0 0 1 2 5]
        results (vec (for [i (range rounds)
                           method (sort (keys @#'ct/particle-methods))
                           policy [:fresh :fork]]
                       [[method policy] (attempt method policy (nth delays (mod i (count delays))) timeout-ms)]))
        hung (remove second results)]
    (reset! stop true)
    (run! deref busy)
    (println "attempts" (count results) "hung" (count hung)
             (into (sorted-map) (frequencies (map first hung))))
    (shutdown-agents)
    (System/exit (if (empty? hung) 0 1))))
