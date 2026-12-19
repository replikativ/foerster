(ns org.replikativ.foerster.effects
  "Probabilistic programming effects: unified choose primitive.

  This provides the fundamental primitive for compositional probabilistic programming:
  - choose: Unified effect for both sampling and observation

  A choose site is a savepoint when its world handles `:inference/choose`
  (inference: `foerster.inference.smc`, `foerster.runtime.trace`); otherwise it is forward
  simulation. Inside a tracked region (`foerster.tracked`) a site is
  recorded directly. A prepared observation can also be recorded directly
  when the replay's handler admits it."
  (:require [org.replikativ.spindel.core :as spindel]
            #?(:clj [org.replikativ.spindel.compiler :as compiler])
            #?(:clj [org.replikativ.spindel.trace :as trace])
            [org.replikativ.spindel.savepoint :as sp]
            [org.replikativ.foerster.tracked :as tracked]
            [org.replikativ.foerster.dist :as dist])
  ;; the task macro knows sample/observe/factor only once this namespace has
  ;; registered them on the JVM, where ClojureScript's macros expand
  #?(:cljs (:require-macros [org.replikativ.foerster.effects])))

;; =============================================================================
;; Public API Shims
;; =============================================================================

(defn choose
  "Unified primitive for probabilistic choice.

  Must only be called inside a task (or spin) body; outside, this throws.

  Examples:
    ;; Sample from prior
    (choose (normal 0 1))

    ;; Observe value
    (choose (normal 0 1) :observe 1.5)

    ;; With explicit ID
    (choose (normal mu sigma) :id :my-param :observe observed)

    ;; With initial value (the first state of a Markov chain)
    (choose (normal 0 1) :init 0.5)"
  [& _]
  (throw (ex-info "choose called outside of a task body" {})))

(defn sample
  "Sample from a distribution (convenience wrapper around choose).

  Examples:
    (sample (normal 0 1))
    (sample (uniform 0 1) :id :my-param)
    (sample (normal 0 1) :id :mu :proposal (normal 0.8 0.5))

  `:proposal` is a distribution a fresh draw under inference comes from
  instead (a guide, possibly computed from the data: amortized inference);
  the weight takes log p − log q, so the target is unchanged. Replays, moves
  and a policy's `:draw` take precedence."
  [dist & opts]
  (apply choose dist opts))

(defn observe
  "Condition on observed value (convenience wrapper around choose).

  Examples:
    (observe (normal mu sigma) observed-value)"
  [dist value & opts]
  (apply choose dist :observe value opts))

;; =============================================================================
;; Choose Effect Handler
;; =============================================================================

(defn- forward-choose
  "A choose site outside inference: forward simulation. A site is addressed
  as under inference and takes its intervention (`intervene!`); otherwise an
  observed site takes its value and scores it into the world's weight, and a
  latent site a fresh draw from its distribution: an external operation for
  a law whose draw is slow (`dist/ExternalDraw`)."
  [source options address]
  (let [w (spindel/current-world)
        {:keys [observe]} options
        interventions (spindel/get-in-world w [:inference :interventions])]
    (cond
      ;; Pearl's do-operator: the value is fixed, nothing is scored
      (contains? interventions address) [:value (get interventions address)]

      ;; observe can be boolean false, or nil (an outcome of a categorical)
      (contains? options :observe)
      (do (spindel/update-in-world! w [:inference :log-weight]
                                    (fn [lw] (+ (or lw 0.0) (dist/logpdf source observe))))
          [:value observe])

      ;; a slow draw runs outside the slice, cancelled with the site's task
      (dist/external-draw? source) [:external (fn [complete!] (dist/-draw-external source complete!))]

      :else [:value (dist/draw source)])))

(defn- forward-options [{:keys [options observed? value]}]
  (cond-> options observed? (assoc :observe value)))

(defn- density-free-site!
  "Refuses what needs a density at a site whose law has none
  (`dist/LawIdentity`): its logpdf is 0 everywhere, so an observation would
  ignore its data and a proposal's weight would be meaningless."
  [address {:keys [dist observed? options]}]
  (when observed?
    (throw (ex-info "A law with no density cannot be observed: score the value with factor instead"
                    {:type ::density-free-observation :address address :law (dist/law-id dist)})))
  (when (contains? options :proposal)
    (throw (ex-info "A site whose law has no density takes no :proposal"
                    {:type ::density-free-proposal :address address :law (dist/law-id dist)}))))

(defn- choose-op
  "Tracked frames own their choices. Otherwise the active trace handler
  decides whether a prepared observation is recorded now or published.
  An unhandled site uses forward simulation."
  [ctx id payload dispatch]
  (let [address (sp/address id ctx)
        w (spindel/current-world)]
    (when (dist/law-identity? (:dist payload)) (density-free-site! address payload))
    (if (= :tracked (tracked/site-mode w ctx))
      (do (when (:stream (:options payload)) (throw (tracked/barrier-ex address)))
          (tracked/tracked-op ctx :inference/choose address payload
                              #(tracked/forward-choose w (:dist payload) (forward-options payload) address)))
      (or (if dispatch
            (dispatch w :inference/choose payload address)
            (when (sp/handled? w :inference/choose)
              (sp/publish-op :inference/choose payload address)))
          (forward-choose (:dist payload) (forward-options payload) address)))))

;; =============================================================================
;; Deterministic sites
;; =============================================================================

(defn deterministic
  "Record `value`, a quantity computed from the program's choices, in the
  trace under its `:id`: it adds no randomness and no weight, and returns
  `value`. Posteriors of it are read from the particles' traces
  (`measure/site-value`); traces carrying the values a model computed are
  also what learned proposals train on.

    (let [h (sample (dist/normal 1.7 0.1) :id :height)
          w (sample (dist/normal 70 10) :id :weight)]
      (deterministic (/ w (* h h)) :id :bmi))

  Must only be called inside a task (or spin) body; outside, this throws."
  [& _]
  (throw (ex-info "deterministic called outside of a task body" {})))

(defn- deterministic-op [value options ctx]
  (let [w (spindel/current-world)
        address (sp/address (:id options) ctx)]
    (case (tracked/site-mode w ctx)
      :tracked (tracked/tracked-op ctx :inference/deterministic address {:value value}
                                   (fn [] [{:value value :note {:deterministic? true}} 0.0]))
      (if (sp/handled? w :inference/deterministic)
        (sp/publish-op :inference/deterministic {:value value} address)
        [:value value]))))

;; =============================================================================
;; Interventions
;; =============================================================================

(defn intervene!
  "Set intervention value (Pearl's do-operator).

  This cuts the connection to parent nodes in the graphical model.
  Used for causal inference and counterfactual queries.

  Example:
    (intervene! :treatment 1.0)  ; Force treatment = 1.0
    (let [outcome (choose (normal treatment 1))]
      outcome)"
  [address value]
  (spindel/update-in-world! (spindel/current-world) [:inference :interventions]
                            (fn [int] (assoc (or int {}) address value)))
  nil)

;; =============================================================================
;; Effect Registration
;; =============================================================================

(def site-options
  "What `sample`, `observe` and `choose` take after the distribution:
  `:id` (the address), `:observe` (the observed value), `:proposal` (a
  distribution fresh draws come from instead), `:init` (a Markov chain's
  first state) and `:stream` (the value arrives from outside, SMC's
  `stream`). Any other key is refused: a misspelt option would otherwise
  be ignored."
  #{:id :observe :proposal :init :stream})

(defn- site-options!
  "`opts` (key value …) as a map, refusing keys `site-options` does not name."
  [opts]
  (when (odd? (count opts))
    (throw (ex-info "Site options come in key-value pairs" {:type ::invalid-site-options :options (vec opts)})))
  (let [options (apply hash-map opts)]
    (when-let [unknown (seq (remove site-options (keys options)))]
      (throw (ex-info (str "Unknown site options " (vec unknown) "; a site takes " site-options)
                      {:type ::invalid-site-options :unknown (vec unknown) :allowed site-options})))
    options))

(defn factor
  "Multiply the weight of this execution by exp(`log-weight`): a score that is
  not the density of a value (a soft constraint, a reward, a likelihood that
  was computed elsewhere).

  `(factor w :barrier true)` is also a barrier of SMC: particles park there
  and the population is resampled, as at an observation — a scored step of a
  program whose data is a score (a verifier's, a value estimate's; see
  `foerster.inference.steer`).

  Must only be called inside a task (or spin) body; outside, this throws."
  [& _]
  (throw (ex-info "factor called outside of a task body" {})))

(defn- factor-op [log-weight barrier ctx]
  (let [w (spindel/current-world)]
    (case (tracked/site-mode w ctx)
      :tracked (let [address (sp/address nil ctx)]
                 (when barrier (throw (tracked/barrier-ex address)))
                 (tracked/tracked-op ctx :inference/factor address {:log-weight log-weight :site (:site ctx)}
                                     (fn [] [{:value nil :note {:log-prob log-weight :log-lik log-weight :factor? true}}
                                             log-weight])))
      (if (sp/handled? w :inference/factor)
        (sp/publish-op :inference/factor
                       (cond-> {:log-weight log-weight :site (:site ctx)} barrier (assoc :barrier true))
                       (sp/address nil ctx))
        (do (spindel/update-in-world! w [:inference :log-weight] (fn [lw] (+ (or lw 0.0) log-weight)))
            [:value nil])))))

(def ^:no-doc choice-required-args {'choose 1 'sample 1 'observe 2})

(defn ^:no-doc prepare-choice
  "Precompute value offsets and flag observations that can be offered inline."
  [{:keys [effect form]}]
  (when-let [option-start (get choice-required-args (symbol (name effect)))]
    (let [args (rest form)
          options (nthnext args option-start)
          keys (take-nth 2 options)]
      (when (and (<= option-start (count args))
                 (even? (count options))
                 (every? site-options keys))
        (cond-> {::option-offsets (zipmap keys (range (inc option-start) (count args) 2))}
          (and (= "observe" (name effect)) (every? #{:id} keys))
          (assoc ::inline-observation? true))))))

(defn- choice-handler [effect]
  (let [observe? (= 'observe effect)
        option-start (get choice-required-args effect)]
    (fn [args ctx]
      (let [prepared (:prepared ctx)
            offsets (::option-offsets prepared)]
        (if (and observe? (::inline-observation? prepared))
          (choose-op ctx (when-let [i (:id offsets)] (nth args i))
                     {:dist (first args) :observed? true :value (second args)
                      :options {} :site (:site ctx)}
                     #?(:clj trace/prepared-op :cljs nil))
          (let [options (if offsets
                          (reduce-kv (fn [opts k i] (assoc opts k (nth args i))) {} offsets)
                          (site-options! (nthnext args option-start)))]
            (choose-op ctx (:id options)
                       {:dist (first args) :observed? (or observe? (contains? options :observe))
                        :value (if observe? (second args) (:observe options))
                        :options (dissoc options :id :observe) :site (:site ctx)}
                       nil)))))))

(def handlers
  "The spindel effect handlers `(fn [args ctx] op)` of the probabilistic effects,
  by name; a namespace that re-exports an effect registers its own symbol
  with the same handler (`foerster.core`)."
  (let [choose (choice-handler 'choose)]
    {'choose choose
     'sample choose
     'observe (choice-handler 'observe)
     'factor (fn [[log-weight & opts] ctx]
               (factor-op log-weight (boolean (:barrier (apply hash-map opts))) ctx))
     'deterministic (fn [[value & opts] ctx] (deterministic-op value (apply hash-map opts) ctx))}))

(defn register-probabilistic-effects!
  "Registers choose, sample, observe, factor and deterministic in namespace
  `ns-name` (default this one) as spindel effects of task bodies
  (`spindel/register-effect!`). Bodies compiled before this do not see them."
  ([] (register-probabilistic-effects! "org.replikativ.foerster.effects"))
  ([ns-name]
   (doseq [[n h] handlers]
     (let [sym (symbol ns-name (name n))]
       (spindel/register-effect! sym h)
       #?(:clj (when (contains? choice-required-args n)
                 (compiler/register-effect-preparer! sym prepare-choice)))))))

;; Auto-register on namespace load
(register-probabilistic-effects!)
