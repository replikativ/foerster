(ns org.replikativ.foerster.runtime.canonical
  "Canonical worlds for inference that runs several times (`:world-policy
  :fork`): one frozen fork of the caller's world per inference, from which
  every run (a particle-MCMC sweep, an IPMCMC node, a BBVI iteration, a
  Markov chain, a tempered-SMC particle, an inference program) forks a world
  of its own. See doc/worlds.md.

  The frozen fork copies Spindel-managed state using a host fork
  (`spindel/fork!`). The inference releases and joins it when the run ends.
  Resource authority and grants (wallets, budget splitting) are unavailable.
  The `:authority` and `:grant` options are refused."
  (:require [is.simm.partial-cps.async :as pcps]
            [org.replikativ.foerster.runtime.lifetime :as lt]
            [org.replikativ.foerster.runtime.trace :as itrace]
            [org.replikativ.spindel.core :as spindel :refer [task]]
            [org.replikativ.foerster.runtime.async :as async :refer [await-op]])
  #?(:cljs (:require-macros [org.replikativ.spindel.core :refer [task]]
                            [org.replikativ.foerster.runtime.async :as async :refer [await-op]])))

(defn- no-authority! [opts]
  (when (or (:authority opts) (:grant opts))
    (throw (ex-info ":authority and :grant are not available yet"
                    {:type ::unsupported-authority}))))

(defn share
  "One of `k` even shares of the wallet `resources`: integer amounts rounded
  down."
  [resources k]
  (when resources
    (into {} (map (fn [[r amount]] [r (if (integer? amount) (quot amount k) (/ amount k))]))
          resources)))

(defn balance-op
  "CPS: what is left in the wallet under `authority`; nil without one (the
  only case for now)."
  [authority _world]
  (fn [resolve reject]
    (if authority
      (reject (ex-info ":authority is not available yet" {:type ::unsupported-authority}))
      (resolve nil))))

(defn frozen-source
  "The frozen fork of the caller's world a multi-run inference runs every
  run from (`with-frozen-caller`), or nil."
  [opts]
  (:org.replikativ.foerster.core/source opts))

(defn with-frozen-caller
  "The entry of every public inference method: `(body opts')`, run when the
  operation starts, with `opts'` naming the inference's lifetime
  (`foerster.runtime.lifetime`): cancelling the task awaiting the
  operation releases every root world the inference created, and the
  lifetime is finished when `body` ends, however it ends.

  Under `:world-policy :fork`, `opts'` also names one frozen fork of the
  caller's world, made once for the whole inference: every run forks its
  own world from it, so all of them see the caller's state as it was when
  inference started, whatever the caller does meanwhile. The fork is
  released after `body` ends. The caller's world is the current one when
  this is called, possibly inside a body; it is forked when the operation
  starts, as host code (spindel forks a world between slices).

  Inside an inference already (`opts` name a lifetime), `(body opts)`:
  the methods a driver runs share its lifetime and frozen fork. `body`
  returns a spindel handle or a CPS operation; this returns a CPS operation."
  [opts body]
  (no-authority! opts)
  (when (or (= :fork (:world-policy opts)) (frozen-source opts))
    (lt/check-fork-options! opts))
  (if (lt/of opts)
    (body opts)
    (let [caller (spindel/current-world)
          fork? (and (= :fork (:world-policy opts :fresh)) (not (frozen-source opts)))]
      (pcps/async
       (let [l (lt/create)
             _ (async/on-cancel! #(lt/cancel! l))
             opts (lt/with opts l)
             [status value]
             (try
               (let [source (when fork? (lt/fork opts caller))]
                 (try
                   (when source (itrace/mark-canonical! source))
                   [:ok (pcps/await (async/op-of (body (cond-> opts
                                                         source (assoc :org.replikativ.foerster.core/source source)))))]
                   (finally
                     (when source (pcps/await (lt/release-op source))))))
               (catch #?(:clj Throwable :cljs :default) error [:error error]))]
         (try (pcps/await (lt/finish-op l))
              (catch #?(:clj Throwable :cljs :default) cleanup
                (when (= :ok status) (throw cleanup))))
         (if (= :error status) (throw value) value))))))

(defn run-options
  "`opts` for a driver whose runs are `foerster.runtime.gfi` runs: inside
  `with-frozen-caller`, `:canonical-source` names the frozen fork each run
  forks (`gfi/run-policy*`); `:world-policy` is consumed."
  [opts]
  (cond-> (dissoc opts :world-policy :org.replikativ.foerster.core/source)
    (frozen-source opts) (assoc :canonical-source (frozen-source opts))))
