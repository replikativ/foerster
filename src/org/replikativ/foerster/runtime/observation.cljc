(ns org.replikativ.foerster.runtime.observation
  "Inline recording for a complete trace. The chain owns the permission,
  the replay driver selects the policy, and the effect handler records the
  ordinary pointwise observation in its current world."
  (:require [org.replikativ.foerster.dist :as dist]
            [org.replikativ.spindel.core :as spindel]
            [org.replikativ.spindel.savepoint :as sp]))

(defn enabled?
  "The current savepoint session has opted into inline observation recording."
  [world]
  (when-let [owner (spindel/get-in-world world [::mode :session])]
    (identical? owner (sp/session world))))

(defn enable!
  "Opt the world and its replay forks in, for the current session only."
  [world]
  (spindel/assoc-in-world! world [::mode] {:session (sp/session world) :active? true}))

(defn active!
  "Whether this replay's driver and policy admit inline recording."
  [world active?]
  (spindel/assoc-in-world! world [::mode :active?] active?))

(defn- normal-score [law value]
  (try
    (dist/logpdf law value)
    (catch #?(:clj Exception :cljs :default) _
      ;; Let the trace driver report a scoring failure at the savepoint.
      nil)))

(defn inline-ready?
  "Whether the current policy allows complete-trace inline recording."
  [world]
  (and (spindel/get-in-world world [::mode :active?])
       (enabled? world)
       (empty? (spindel/get-in-world world [:inference :interventions]))))

(defn- entry [sequence barrier payload score]
  {:site :inference/choose :seq sequence :payload payload :value (:value payload)
   :note {:dist (:dist payload) :log-prob score :log-lik score
          :observed? true :barrier barrier}
   :savepoint nil})

(defn- append-observation [state address payload score]
  (let [sequence (inc (or (:savepoint/seq state) 0))
        barrier (inc (or (get-in state [:inference :barriers]) 0))]
    (-> state
        (assoc :savepoint/seq sequence)
        (assoc-in [:inference :barriers] barrier)
        (update-in [:inference :log-weight] (fnil + 0.0) score)
        (update-in [:savepoint/trace :trace/order] (fnil conj []) address)
        (assoc-in [:savepoint/trace :trace/entries address] (entry sequence barrier payload score)))))

(defn- ordinary-normal?
  [{:keys [dist value observed? options]}]
  (and observed?
       (instance? #?(:clj org.replikativ.foerster.dist.Normal :cljs dist/Normal) dist)
       (number? value) (number? (:mu dist)) (number? (:sigma dist))
       (empty? options)))

(defn record-inline!
  "Return the effect's value op if an ordinary Normal observation was
  recorded inline. Other sites fall through to the savepoint handler."
  [world address {:keys [dist value] :as payload}]
  (when (and (ordinary-normal? payload)
             (inline-ready? world)
             ;; The savepoint recorder reports duplicates on the driver's
             ;; error path. Keep that behavior, including inside model try/catch.
             (not (spindel/get-in-world world [:savepoint/trace :trace/entries address])))
    (when-let [score (normal-score dist value)]
      (spindel/swap-world! world append-observation address payload score)
      [:value value])))
