(ns org.replikativ.foerster.cancel-stress
  "Stress probe: a background MH inference cancelled just after it starts
  must join. Each attempt starts `infer-op` (MH, 2 chains × 100k iterations)
  as a task, cancels it 0-10 ms later while eight threads keep every core
  busy, and waits for the task to join. Not part of the suite: a hang is a
  rare interleaving (a release landing between a run's end and its
  delivery), so it needs many attempts under load.

    clojure -M:cancel-stress [attempts [join-timeout-ms]]

  Defaults: 1000 attempts, 15000 ms. Exits 0 when every attempt joined, 1
  otherwise; every attempt is bounded by the join timeout, so a run takes at
  most attempts × timeout."
  (:require [org.replikativ.foerster.core :as fc]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.effects :refer [observe sample]]
            [org.replikativ.foerster.runtime.async :as async]
            [org.replikativ.spindel.core :as spindel :refer [task]]))

(defn- model []
  (task (let [mu (sample (dist/normal 0.0 1.0))]
          (observe (dist/normal mu 1.0) 1.0)
          mu)))

(defn- attempt
  "Whether the task joined within `timeout-ms` after its cancellation, which
  lands `delay-ms` after it started."
  [delay-ms timeout-ms]
  (let [w (spindel/world)
        t (binding [spindel/*world* w]
            (async/as-task (fc/infer-op model {:method :mh :iterations 100000 :chains 2})))
        joined (promise)]
    (spindel/on-joined t #(deliver joined true))
    (when (pos? delay-ms) (Thread/sleep (long delay-ms)))
    (spindel/cancel-task! t)
    (let [ok (deref joined timeout-ms false)]
      (when ok (spindel/release-world! w))
      ok)))

(defn -main [& [n timeout-ms]]
  (let [n (if n (parse-long n) 1000)
        timeout-ms (if timeout-ms (parse-long timeout-ms) 15000)
        stop (atom false)
        busy (doall (for [_ (range 8)]
                      (future (loop [x 0] (when-not @stop (recur (unchecked-inc x)))))))
        delays [0 1 2 5 10]
        results (vec (for [i (range n)]
                       (let [d (nth delays (mod i (count delays)))]
                         [d (attempt d timeout-ms)])))
        hung (count (remove second results))]
    (reset! stop true)
    (run! deref busy)
    (println "attempts" n "hung" hung "by delay"
             (into (sorted-map) (frequencies (map first (remove second results)))))
    (shutdown-agents)
    (System/exit (if (zero? hung) 0 1))))
