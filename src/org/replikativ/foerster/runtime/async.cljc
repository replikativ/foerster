(ns org.replikativ.foerster.runtime.async
  "Where foerster's code runs on spindel's worlds.

  Inference drivers are host code: partial-cps `async` blocks returning CPS
  operations `(fn [resolve reject])`, which await with `pcps/await` and may
  call into any world (sessions, particle worlds). Models are spindel tasks. The
  savepoint and trace layers deliver as host code (`savepoint/off-world`).

  `op-of` makes a spindel handle a CPS operation, for a driver awaiting a task.
  `as-task` makes a driver's operation a task, for the public entry points:
  started off-world, so the driver never runs inside the caller's world.
  `await-op`, in a task body, awaits either."
  (:require [org.replikativ.spindel.core :as spindel :refer [task]]
            [org.replikativ.spindel.host :as hs]
            [org.replikativ.spindel.savepoint :as sp])
  #?(:cljs (:require-macros [org.replikativ.foerster.runtime.async]
                            [org.replikativ.spindel.core :refer [task]])))

(defn op-of
  "`x` as a CPS operation: a spindel handle settles it once (its first settled
  value or error), delivered as host code (`savepoint/off-world`: never
  inside the handle's world, so the driver continuing may call into any
  world); anything else is taken as an operation already."
  [x]
  (if (spindel/handle? x)
    (fn [resolve reject]
      (let [done (atom false)
            stop (volatile! nil)
            deliver! (sp/off-world (fn [[v err?]] (if err? (reject v) (resolve v))))
            cb (fn [v err?]
                 (when (compare-and-set! done false true)
                   (when-let [s @stop] (s))
                   (deliver! [v err?])))]
        (vreset! stop (spindel/observe! x cb))
        (when @done (@stop))))
    x))

(defn now
  "`(apply f args)` as a CPS operation (a synchronous savepoint-layer call,
  e.g. `sp/fork!`, where an operation is expected); a throw rejects."
  [f & args]
  (fn [resolve reject]
    (let [[ok v] (try [true (apply f args)]
                      (catch #?(:clj Throwable :cljs :default) e [false e]))]
      (if ok (resolve v) (reject v)))))

(def ^:dynamic *on-cancel*
  "While `external-of` starts an operation: registers a fn run when the task
  awaiting it is cancelled (`on-cancel!`)."
  nil)

(defn on-cancel!
  "Registers `f` to run (once, as host code) when the task awaiting the
  operation being started is cancelled; at once when it already was. Only
  while an operation starts under `external-of`, before its first await;
  elsewhere it does nothing."
  [f]
  (when-let [register *on-cancel*] (register f)))

(defn external-of
  "The `spindel/external` operation completing with CPS operation `op`, started
  on the host executor: never inside the world whose body awaits it. That
  world is selected (`spindel/with-world`) while `op` starts, so a driver may take it
  as its caller's world (`with-world`). Cancelling the awaiting task runs
  what `op` registered with `on-cancel!`; the operation still completes
  (its value dropped), so the task's resource joins when the driver has
  unwound."
  [op]
  (fn [complete!]
    (let [w (spindel/current-world)
          cell (atom {:cancelled? false :hooks []})
          run! (fn [fs] (when (seq fs)
                          (hs/execute! (hs/executor)
                                       (fn [] (doseq [f fs]
                                                (try (f) (catch #?(:clj Throwable :cljs :default) _ nil)))))))
          register (fn [f]
                     (let [[before _] (swap-vals! cell #(if (:cancelled? %) % (update % :hooks conj f)))]
                       (when (:cancelled? before) (run! [f]))))]
      (hs/execute! (hs/executor)
                   (fn [] (spindel/with-world w
                            (binding [*on-cancel* register]
                              (try (op complete! (fn [e] (complete! e true)))
                                   (catch #?(:clj Throwable :cljs :default) e (complete! e true)))))))
      (fn cancel []
        (let [[before _] (swap-vals! cell assoc :cancelled? true :hooks [])]
          (when-not (:cancelled? before) (run! (:hooks before))))
        nil))))

(defn with-world
  "`(f)` under `spindel/with-world` of `w`: a driver calls a user function that
  may create tasks (a backend, a validator) in its caller's world `w`,
  taken where the driver started, also after it awaited (as host code no
  world is bound)."
  [w f]
  (spindel/with-world w (f)))

#?(:clj
   (defmacro await-op
     "In a task body: the value of `x`, a spindel handle or a CPS operation."
     [x]
     `(let [x# ~x]
        (if (spindel/handle? x#)
          (spindel/await x#)
          (spindel/external (external-of x#))))))

(defn as-task
  "A task (in the current world: a body's, or the one `spindel/with-world` selects)
  resolving the CPS operation `op`, which runs as host code."
  [op]
  ;; `await-op` spelled out: ClojureScript cannot expand this namespace's own
  ;; macro here
  (task (if (spindel/handle? op) (spindel/await op) (spindel/external (external-of op)))))
