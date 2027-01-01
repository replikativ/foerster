(ns org.replikativ.foerster.runtime.trace
  "Probabilistic programs as traced computations.

  `sample`, `observe` and `factor` publish savepoints (sites
  `:inference/choose` and `:inference/factor`), so a probabilistic program is
  run and replayed by `spindel.trace` like any other computation. This
  namespace adds what is specific to inference and nothing else: a policy that
  scores, pure functions over scored traces, and Metropolis-Hastings as replay
  plus an accept step.

  Every entry's `:note` carries

    :dist          the site's distribution (nil for a factor)
    :log-prob      log density of the entry's value under :dist, for EVERY
                   site, sampled ones included (a factor's weight)
    :log-proposal  log density under whatever drew the value; absent when the
                   value was not drawn (observed, constrained, kept)
    :observed? :constrained? :kept? :symmetric? :factor?

  A `deterministic` site is recorded with `{:deterministic? true}` only; it is
  not among `entries`, so it neither scores nor moves.

  and the world accumulates the importance weight at `[:inference
  :log-weight]`: `log p` of what was observed, constrained or factored, and
  `log p - log q` of what a proposal drew. A policy writes it to the world it
  is about to resume, so the weight of a fork starts from the weight at its
  site."
  (:require [is.simm.partial-cps.async :as pcps]
            [replikativ.logging :as log]
            [org.replikativ.foerster.runtime.trace-owner :as owner]
            [org.replikativ.foerster.runtime.choice :as choice]
            [org.replikativ.foerster.runtime.region :as region]
            [org.replikativ.foerster.runtime.lifetime :as lt]
            [org.replikativ.foerster.tracked :as tracked]
            [org.replikativ.foerster.effects]
            [org.replikativ.spindel.core :as spindel]
            [org.replikativ.spindel.trace :as trace]
            [org.replikativ.spindel.savepoint :as sp]
            [org.replikativ.foerster.select :as sel]
            [org.replikativ.foerster.model.mechanism :as mech]
            [org.replikativ.foerster.weights :as weights]
            [org.replikativ.foerster.random :as random]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.proposal :as proposal])
  #?(:cljs (:require-macros [is.simm.partial-cps.async :as pcps])))

(def choose-site :inference/choose)
(def factor-site :inference/factor)
(def deterministic-site :inference/deterministic)

;; =============================================================================
;; The scoring policy
;; =============================================================================

(defn- add-weight!
  "Adds `w` to `world`'s weight; while a tracked site is decided, to its
  contribution instead (`tracked/*weight-sink*`), which reaches the weight
  once its region delivers."
  [world w]
  (if-let [sink tracked/*weight-sink*]
    (vswap! sink + w)
    (spindel/update-in-world! world [:inference :log-weight] (fn [x] (+ (or x 0.0) w)))))

(defn- finite? [x]
  (and (number? x)
       #?(:clj (not (Double/isInfinite (double x))) :cljs (js/isFinite x))
       #?(:clj (not (Double/isNaN (double x))) :cljs true)))

(defn- shifted
  "`dist` moved by `delta`: x = x₀ + δ, x₀ ~ dist."
  [dist delta]
  (mech/shifted dist delta))

(defn- intervention-pairs
  "`interventions` as [selector transform] pairs. A key that is not a
  selector is an address; a value that is not a transform map is `{:do v}`
  (the form `foerster.effects/intervene!` writes)."
  [interventions]
  (for [[k v] interventions]
    [(if (fn? k) k (sel/id k))
     (if (and (map? v) (some #{:do :dist :shift :policy} (keys v))) v {:do v})]))

(defn- intervention-for [opts sp]
  (let [world (:savepoint/world sp)
        pairs (::intervention-pairs opts)
        interventions (spindel/get-in-world world [:inference :interventions])]
    (when (or (seq pairs) (seq interventions))
      (let [d (sel/describe sp)
            match (fn [[selects? transform]] (when (selects? d) transform))]
        (or (some match pairs)
            (some match (intervention-pairs interventions)))))))

(defn- choices-so-far
  "{address value} of the sample sites this computation decided so far."
  [world]
  (into {} (keep (fn [[address entry]]
                   (when (= :inference/choose (:site entry)) [address (:value entry)])))
        (:trace/entries (spindel/get-in-world world [:savepoint/trace]))))

(declare decide-choose)

(defn- decide-intervened
  "A site under an intervention. `{:do v}` and `{:policy f}` fix the value
  (f sees the choices made so far) and score nothing: the site is no longer
  random. `{:dist d}` and `{:shift δ}` replace the site's mechanism and decide
  it as a site of the new distribution."
  [opts sp old-entry {:keys [policy dist shift coupling] :as transform}]
  (let [payload (:savepoint/payload sp)
        world (:savepoint/world sp)]
    (cond
      (contains? transform :do)
      {:value (:do transform)
       :note {:dist (:dist payload) :log-prob 0.0 :intervened? true :constrained? true}}

      policy
      {:value (policy (choices-so-far world))
       :note {:dist (:dist payload) :log-prob 0.0 :intervened? true :constrained? true}}

      :else
      (let [new-dist (or dist (shifted (:dist payload) shift))
            _ (when-not (contains? #{nil :preserve :fresh} coupling)
                (throw (ex-info "Mechanism coupling must be :preserve or :fresh"
                                {:type ::invalid-intervention :coupling coupling})))
            decision (if (= :fresh coupling)
                       (let [v (dist/draw new-dist)]
                         {:value v :note {:dist new-dist :log-prob (dist/logpdf new-dist v) :fresh-noise? true}})
                       (decide-choose (assoc opts ::no-interventions true)
                                      (assoc sp :savepoint/payload (assoc payload :dist new-dist))
                                      old-entry))]
        (assoc-in decision [:note :intervened?] true)))))

(defn barrier-site?
  "Whether a savepoint is where SMC parks a particle: an observation, a
  stream site, or a factor marked `:barrier`."
  [sp]
  (let [payload (:savepoint/payload sp)]
    (boolean (or (:observed? payload) (:stream (:options payload)) (:barrier payload)))))

(defn- count-barrier!
  "The barrier index of a choose site in its world: how many barrier sites
  (`barrier-site?`) its run has decided, this one included. Kept in the
  world, so a fork or a replay continues the count from where it starts."
  [sp]
  (let [world (:savepoint/world sp)]
    (if (barrier-site? sp)
      (get-in (spindel/update-in-world! world [:inference :barriers] (fnil inc 0)) [:inference :barriers])
      (or (spindel/get-in-world world [:inference :barriers]) 0))))

(defn inherit-decision!
  "Gives `child`, a fork or copy of the decided savepoint `sp`, what the
  controller wrote in `sp`'s world after `sp` was reached: its trace entry,
  weight and barrier count, and the handlers installed since (a particle
  continuing in a replay's world is handed to its controller there). An
  instance starts as `sp`'s world was when `sp` was reached; a particle
  resampled at a barrier continues after it."
  [sp child]
  (let [from (:savepoint/world sp) to (:savepoint/world child)
        state (spindel/world-state from)]
    (spindel/swap-world! to merge (select-keys state [:inference :savepoint/trace :savepoint/handlers]))
    child))

(defn- original-function?
  "A wrapper may copy metadata while adding checks or callbacks. Only
  the original function can authorize a shortcut around its invocation."
  [p owner-key]
  (let [owner (owner-key (meta p))]
    (and (volatile? owner) (identical? p @owner))))

(defn ^:no-doc original-policy? [p] (original-function? p ::policy-owner))

(defn policy-options
  "The options a `policy` was made from, or nil for another function."
  [policy]
  (::options (meta policy)))

(declare policy)

(defn with-proposal
  "`opts` with its `:proposal` (a `foerster.proposal`) made its `:policy`'s
  `:draw`: the particle methods' `:proposal` option. The prior needs no
  policy. A policy that is not made by `policy`, or that has its own
  `:draw`, cannot take one, and is refused."
  [{p :proposal pol :policy :as opts}]
  (cond
    (nil? p) opts
    (not (proposal/proposal? p))
    (throw (ex-info ":proposal is a foerster.proposal (prior, distribution, random-walk, from-fn …)"
                    {:type ::invalid-proposal :proposal p}))
    (proposal/prior? p) (dissoc opts :proposal)
    :else
    (let [base (if pol
                 (or (policy-options pol)
                     (throw (ex-info ":proposal needs a :policy made by foerster.runtime.trace/policy"
                                     {:type ::invalid-proposal})))
                 {})]
      (when (:draw base)
        (throw (ex-info ":proposal and a :policy with its own :draw both propose: pass one"
                        {:type ::invalid-proposal})))
      (assoc (dissoc opts :proposal) :policy (policy (assoc base :draw p))))))

(defn- tempered
  "`log-lik` under the policy's `:temperature` β: β·log-lik, and 0 at β = 0
  (the prior, whatever the likelihood)."
  [{:keys [temperature]} log-lik]
  (cond (nil? temperature) log-lik
        (zero? temperature) 0.0
        :else (* temperature log-lik)))

(defn target-temperature
  "Effective target beta: explicit context, then policy options, then one."
  [opts]
  (let [beta (or (:temperature opts) (get-in opts [:policy-options :temperature]) 1.0)]
    (when-not (and (number? beta) (<= 0.0 beta 1.0))
      (throw (ex-info "Target temperature must be in [0,1]" {:type ::invalid-temperature :temperature beta})))
    beta))

(defn tempered-score
  "The log target of a trace entry at temperature `beta`, for entries recorded
  under any temperature: observations and factors by their `:log-lik`, a
  site drawn from its own draw density (a block's :sample) by that density
  plus β times the rest of its target (see `decide-choose`)."
  [beta]
  (fn [{:keys [note value]}]
    (if-let [l (:log-lik note)]
      (+ (:log-base note 0.0) (cond (zero? beta) 0.0 :else (* beta l)))
      (if (and (not= 1.0 (double beta)) (:dist note)
               (not (some note [:observed? :constrained? :intervened? :counterfactual? :simulated?])))
        (if-let [base (dist/-draw-logpdf (:dist note) value)]
          (+ base (if (zero? beta) 0.0 (* beta (- (:log-prob note) base))))
          (:log-prob note))
        (:log-prob note)))))

(declare decide-choose*)

(defn- temper-drawn-site
  "Under `:temperature` β, a latent site whose law has its own draw density q
  (a block's :sample-log-density) follows the geometric path from q to its
  target t: q^(1-β)·t^β. Its note keeps the base log q (`:log-base`) and the
  untempered rest log t - log q (`:log-lik`), as an observation keeps its
  likelihood, and the weight its decision added counts that rest at β. At
  β = 0 the site is its draw density, at β = 1 its target."
  [{:keys [temperature]} world {:keys [value note] :as decision}]
  (let [{:keys [dist log-prob observed?]} note]
    (if (or (nil? temperature) (= 1.0 (double temperature)) observed? (nil? dist)
            (some note [:constrained? :intervened? :counterfactual? :simulated? :log-lik]))
      decision
      (if-let [base (dist/-draw-logpdf dist value)]
        (let [rest (- log-prob base)
              tempered-rest (cond (nil? temperature) rest (zero? temperature) 0.0 :else (* temperature rest))]
          ;; a draw or a non-symmetric proposal weighed the full rest
          (when (and (contains? note :log-proposal) (not (:symmetric? note)))
            (add-weight! world (- tempered-rest rest)))
          (assoc decision :note (assoc note :log-prob (+ base tempered-rest)
                                       :log-base base :log-lik rest)))
        decision))))

(declare world-legacy-trace)

(defn- site-of
  "The `foerster.proposal` site of the savepoint `sp`, with `old-entry`'s
  value when the trace being moved has one."
  [sp old-entry]
  (let [{:keys [dist options]} (:savepoint/payload sp)
        world (:savepoint/world sp)]
    (cond-> {:address (:savepoint/address sp) :dist dist :options options
             :trace (delay (world-legacy-trace world))}
      old-entry (assoc :old (:value old-entry)))))

(defn as-draw
  "A policy `:draw`, `(fn [sp old-entry])`, from a `foerster.proposal` (or
  `d` itself when it is already such a function). A proposal's `:log-q`
  becomes the draw's `:log-proposal`; when it moves a site that had a value
  and is not the prior, its density of proposing that old value back,
  `:reverse-log-proposal`, is what an MH move scores the reverse with
  (`mh-log-ratio`)."
  [d]
  (if-not (proposal/proposal? d)
    d
    (fn [sp old-entry]
      (let [site (site-of sp old-entry)]
        (proposal/decision d site)))))

(defn targeted
  "`draw` (a policy `:draw`: a function or a `foerster.proposal`) deciding
  the sites `targets` only, nil elsewhere. A move whose `:draw` is made by
  this can rewrite tracked sites cheaply (`reexecute`): it is known to
  decide nothing a cheap move does not re-run."
  [targets draw]
  (let [targets (set targets)
        d (as-draw draw)
        owner (volatile! nil)
        f (with-meta (fn [sp old-entry]
                       (when (contains? targets (:savepoint/address sp)) (d sp old-entry)))
            {::targets targets ::draw-owner owner})]
    (vreset! owner f)))

(defn- decide-choose
  "A choose site's decision; the note keeps the site's own `:proposal`, the
  law a replay draws it from afresh (see `mh-log-ratio`)."
  [opts sp old-entry]
  (let [decision (temper-drawn-site opts (:savepoint/world sp)
                                    (decide-choose* opts sp old-entry))]
    (if-let [q (:proposal (:options (:savepoint/payload sp)))]
      (assoc-in decision [:note :proposal] q)
      decision)))

(defn- decide-choose*
  [{:keys [constraints draw] :as opts} sp old-entry]
  (let [{:keys [dist observed? value]} (:savepoint/payload sp)
        world (:savepoint/world sp)
        address (:savepoint/address sp)
        intervention (when-not (::no-interventions opts)
                       (intervention-for opts sp))]
    (cond
      ;; Pearl's do-operator and its soft/shift/policy variants
      intervention
      (decide-intervened opts sp old-entry intervention)

      ;; a counterfactual world: the site's mechanism under its (possibly
      ;; new) parents, fed the noise abducted from the factual world. This
      ;; comes before `observed?`: an observed site is predicted, not held
      ;; at its data.
      (and (contains? (:noise opts) address) (mech/mechanism? dist))
      (let [v (mech/push dist (get (:noise opts) address))]
        {:value v :note {:dist dist :log-prob (dist/logpdf dist v) :counterfactual? true}})

      ;; A twin predicts even an observed site. Leaving the original data
      ;; clamped would silently combine factual and hypothetical worlds.
      (some? (:noise opts))
      (if (:strict? opts)
        (throw (ex-info "Counterfactual site has no compatible factual noise"
                        {:type ::incomplete-coupling :address address
                         :reason (if (contains? (:noise opts) address)
                                   :unsupported-mechanism :missing-noise)}))
        (let [v (dist/draw dist)]
          {:value v :note {:dist dist :log-prob (dist/logpdf dist v) :unaligned? true}}))

      ;; a predictive run: the observed site draws a fresh value from its
      ;; law instead of scoring the data, and adds nothing to the weight
      (and observed? (:simulate-observed? opts))
      (let [v (dist/draw dist)]
        {:value v :note {:dist dist :log-prob (dist/logpdf dist v) :simulated? true}})

      :else
      (let [drawn (when-not (or observed? (contains? constraints address))
                    (or (choice/forced opts address)
                        (when draw ((as-draw draw) sp old-entry))))
            {:keys [weight] :as decision}
            (choice/plain dist address observed? value (:options (:savepoint/payload sp)) opts old-entry drawn dist/draw)]
        (when (some? weight) (add-weight! world weight))
        (dissoc decision :weight)))))

(defn policy
  "The scoring policy.

  Options:
    :constraints {address value} fix those sample sites; their density enters
                 the weight
    :keep?       reuse the value a sample site had in the replayed trace,
                 rescored under the site's distribution NOW. A site that was
                 constrained stays constrained. A latent value that fell
                 outside its site's new support is drawn again (`:redrawn?`,
                 see `mh-log-ratio`), unless :out-of-support is :keep
    :out-of-support :keep — with :keep?, keep such a value anyway, scored
                 −∞ (Gen's `update`: the new trace has density zero)
    :draw        (fn [sp old-entry]) -> nil (not my site) or
                 {:value v :log-proposal lq}, or {:value v :symmetric? true}
                 for a symmetric move around the old value
    :interventions {selector transform}: a selected sample site takes
                 `{:do v}` (that value, no score), `{:policy (fn [choices])}`
                 (a value from the choices made so far), `{:dist d}` (a new
                 mechanism) or `{:shift δ}` (the old one moved by δ). A key
                 that is not a selector (`foerster.select`) is an address; the
                 world's `[:inference :interventions]` (`intervene!`) apply too
                 Mechanism replacements preserve factual noise by default;
                 :coupling :fresh explicitly introduces independent noise.
    :noise       {address u}: the site takes its mechanism's value for u
                 (`foerster.model.mechanism`), observed sites included — a
                 counterfactual world. Sites without noise are marked
                 `:unaligned?`
    :strict?     with :noise, refuse a site without compatible factual noise;
                 otherwise draw fresh, including observed sites
    :simulate-observed? true: observed sites draw a fresh value from their
                 distribution instead of scoring the data (predictive runs:
                 with `:constraints` holding a posterior draw's latents)
    :temperature β in [0, 1]: observations and factors count β·log p — the
                 target p(x)·L(x)^β of tempered SMC (`foerster.inference.tempering`).
                 Their notes keep `:log-lik`, the untempered log p
    :init?       start a sample site at its `:init` option. Only for the
                 first state of a Markov chain, which may be anything; an
                 `:init` value is not a draw, so it has no place in a move or
                 in a weighted sample.
    :else        policy for every other site (default: its payload)

  With no options, fresh draws use the sample site's `:proposal` when
  supplied, otherwise its prior. Observations are scored.

  Every choose entry's note records `:barrier`, its barrier index (see
  `barrier-site?`); `policy-options` recovers the options."
  ([] (policy nil))
  ([{fallback :else :as opts}]
   (let [fallback (or fallback trace/payload-policy)
         prepared (if (seq (:interventions opts))
                    (assoc opts ::intervention-pairs (vec (intervention-pairs (:interventions opts))))
                    opts)]
     ;; Bind identity once before publication. Keep the reference local to
     ;; this policy so neither worlds nor policies need a global registry.
     (let [owner (volatile! nil)
           f (with-meta
               (fn [sp old-entry]
                 (let [site (:savepoint/site sp)]
                   (cond
                     (= choose-site site)
                     (cond-> (random/in-world-stream (:savepoint/world sp) (:savepoint/address sp)
                                                     #(decide-choose prepared sp old-entry))
                       ;; a tracked site never parks: it is no barrier and counts none
                       (not (::tracked/tracked? sp)) (assoc-in [:note :barrier] (count-barrier! sp))
                     ;; with :noise, a site that got no factual noise (it did not
                     ;; exist in the factual world, or its law is not a mechanism)
                     ;; is reported
                       (and (:noise opts) (not (contains? (:noise opts) (:savepoint/address sp))))
                       (update :note (fn [n] (if (:intervened? n) n (assoc n :unaligned? true)))))

                     (= deterministic-site site)
                     (let [intervention (intervention-for prepared sp)]
                       (if intervention
                         (if (or (contains? intervention :do) (:policy intervention))
                           (update (decide-intervened prepared sp old-entry intervention)
                                   :note assoc :deterministic? true)
                           (throw (ex-info "A deterministic intervention needs :do or :policy"
                                           {:type ::invalid-intervention :intervention intervention})))
                         {:value (:value (:savepoint/payload sp)) :note {:deterministic? true}}))

                     (= factor-site site)
                     (let [w (:log-weight (:savepoint/payload sp))
                           tw (tempered opts w)]
                       (add-weight! (:savepoint/world sp) tw)
                       {:value nil :note (cond-> {:log-prob tw :log-lik w :factor? true}
                                           (not (::tracked/tracked? sp)) (assoc :barrier (count-barrier! sp)))})

                     ;; the start of a tracked region: its controller is the
                     ;; driver's policy (`run`, `replay-sound`, SMC), not this one
                     (= tracked/tracked-site site)
                     {:value nil}

                     :else (fallback sp old-entry))))
               {::options opts ::policy-owner owner})]
       (vreset! owner f)))))

(defn site-law
  "How `policy` (made by `policy`) decides the latent sample site `sp`, for a
  driver that sums over a site's values instead of drawing one
  (`foerster.inference.enumerate`): `{:fixed? true}` when the policy sets the value
  without drawing it — a `{:do v}` or `{:policy f}` intervention (the
  policy's own or the world's, `intervene!`) selects the site, or a
  constraint names its address — else `{:dist d}`, the law the value is
  drawn from: the site's own, or the one a `{:dist d}` or `{:shift δ}`
  intervention puts in its place. Deciding the site under the policy with
  `{address v}` added to its constraints then scores v under that law. The
  precedence is the policy's (`decide-choose`). A mechanism replacement with
  `:coupling :fresh` draws whatever the constraints say, and a
  counterfactual policy (`:noise`) predicts rather than scores: neither has
  a law to sum over, so both are refused."
  [policy sp]
  (let [opts (if (contains? (meta policy) ::options)
               (policy-options policy)
               (throw (ex-info "A site's law needs a policy made by foerster.runtime.trace/policy"
                               {:type ::opaque-policy})))
        prepared (assoc opts ::intervention-pairs (vec (intervention-pairs (:interventions opts))))
        {:keys [dist]} (:savepoint/payload sp)
        address (:savepoint/address sp)
        {:keys [shift coupling] :as intervention} (intervention-for prepared sp)]
    (cond
      (or (contains? intervention :do) (:policy intervention)) {:fixed? true}

      (= :fresh coupling)
      (throw (ex-info "A mechanism replacement with :coupling :fresh has no law to sum over"
                      {:type ::unsummable-site :address address}))

      (some? (:noise opts))
      (throw (ex-info "A counterfactual policy (:noise) predicts its sites; it has no law to sum over"
                      {:type ::unsummable-site :address address}))

      ;; under a mechanism replacement too: the new law scores the constraint
      (contains? (:constraints opts) address) {:fixed? true}

      intervention {:dist (or (:dist intervention) (shifted dist shift))}

      :else {:dist dist})))

;; =============================================================================
;; Scored traces
;; =============================================================================

(defn entries
  "The inference entries of `trace` in program order, each with its :address."
  [trace]
  (into []
        (comp (map (fn [address]
                     (assoc (get-in trace [:trace/entries address]) :address address)))
              (filter #(#{choose-site factor-site} (:site %))))
        (:trace/order trace)))

(defn anchor?
  "Whether a site is worth an anchor: only a site a move can start from. An
  observe or a factor is never replayed from, and an anchor keeps the world
  as it was at its site until it is disposed. The start of a tracked region
  (`tracked/tracked-site`) is one: a move that cannot re-run the region's
  computations rebuilds the region from it. Pass as :anchor? to trace/run
  and trace/replay."
  [sp]
  (let [site (:savepoint/site sp)]
    (or (= tracked/tracked-site site) (= region/entry-site site)
        (and (= choose-site site)
             (not (:observed? (:savepoint/payload sp)))))))

(def ^:private canonical-start
  "`foerster.inference.smc/start-site`, the savepoint a canonical model publishes
  before anything else (named here: smc requires this namespace)."
  :org.replikativ.foerster.inference.smc/start)

(defn canonical?
  "Whether `trace` runs in canonical worlds (`:world-policy :fork`): forks
  of a caller's world whose state the model may read and write."
  [trace]
  (boolean (some-> (:trace/world trace) (spindel/get-in-world [:inference :canonical?]))))

(defn canonical-anchor?
  "`anchor?` for a run in canonical worlds: also the start site, so a move
  can re-execute the model from its start when no later anchor precedes
  its sites (a keyed model, whose sites take no anchors)."
  [sp]
  (or (= canonical-start (:savepoint/site sp)) (anchor? sp)))

(defn mark-canonical!
  "Mark `world`, a fork of the caller's world in which a model is about to
  run (`:world-policy :fork`), as canonical."
  [world]
  (spindel/assoc-in-world! world [:inference :canonical?] true))

(defn- stopping-replay
  "`op` (a replay) rejecting when its trace ended in an error that means the
  inference was cancelled: a move must not take that for a rejected
  proposal and go on."
  [op]
  (fn [resolve reject]
    (op (fn [t] (let [e (:trace/error t)]
                  (if (and e (lt/stopping? e)) (reject e) (resolve t))))
        reject)))

(declare with-latent)

(defn- controlling
  "`policy` installing itself as the controller of the tracked region about
  to start (`tracked/install-controller!`), at the region's start site, with
  `trace`'s entries (or none) as the ones its `:keep?` reads. The controller
  is the policy a driver runs with, not one a wrapper delegates to, so a
  wrapper's own checks apply to the region's sites as to the others."
  ([policy trace] (controlling policy trace false))
  ([policy trace region?] (controlling policy trace region? (policy-options policy)))
  ([policy trace region? region-options]
   (let [entries (:trace/entries trace)
         first-site? (when (region/authorized? trace) (volatile! true))]
     (with-meta
       (fn [sp old-entry]
         (when (and first-site? @first-site?)
           (vreset! first-site? false)
           (region/configure! (:savepoint/world sp) trace region?))
         (let [decision (policy sp old-entry)]
           (when (= tracked/tracked-site (:savepoint/site sp))
             (tracked/install-controller! (:savepoint/world sp) {:policy policy :old-entries entries}))
           (if (and region? (= region/entry-site (:savepoint/site sp)))
             (region/entry-decision sp region-options trace decision)
             decision)))
       (meta policy)))))

(defn- replay-opts
  "The options of `opts` `trace/replay` reads (it refuses any other key)."
  [opts]
  (cond-> (select-keys opts [:anchor? :until :seed])
    (:until opts) (update :until (fn [until]
                                   (fn [sp]
                                     (and (not= region/entry-site (:savepoint/site sp))
                                          (until sp)))))))

(defn replay-sound
  "`trace/replay` of `trace` from `address`. On spindel a replay is an
  instance of the anchor (the world as it was at the site), so it adopts
  nothing from the replayed world and is sound whatever the run wrote;
  `reuse?` is accepted and ignored. A tracked region the replay rebuilds is
  decided by `policy`, keeping from `trace`'s entries."
  ([trace address policy opts]
   (let [op (stopping-replay (trace/replay trace address (controlling policy trace) (replay-opts opts)))]
     (fn [resolve reject] (op (comp resolve with-latent) reject))))
  ([trace address policy opts _reuse?] (replay-sound trace address policy opts)))

(defn run
  "`spindel.trace/run` of `f` in `session` under `policy`, which decides the
  sites of a tracked region the run starts (`tracked/install-controller!`).
  Inference runs its programs through this, not through `trace/run`. The
  trace carries its latent index."
  ([session f policy] (run session f policy nil))
  ([session f policy opts]
   (let [region? (and (::regions? opts) (nil? (:until opts))
                      (identical? anchor? (:anchor? opts))
                      (original-policy? policy) (region/policy-supported? (policy-options policy)))
         op (trace/run session (if region? #(region/authorized-task f) f)
                       (controlling policy nil region?) (select-keys opts [:anchor? :until]))]
     (fn [resolve reject]
       (op (if region? (comp resolve with-latent region/attach) (comp resolve with-latent)) reject)))))

(defn latent?
  "Whether a trace entry is a sample site inference may move: not observed,
  not constrained."
  [entry]
  (and (= choose-site (:site entry))
       (not (:observed? (:note entry)))
       (not (:constrained? (:note entry)))))

(defn latent-addresses
  "Addresses of the sample sites of `trace` that inference may move."
  [{order :trace/order entries :trace/entries}]
  (into [] (filter #(latent? (get entries %))) order))

(defn latent-index
  "{:addresses [address …] :position {address i}} of the latent sites of
  `trace`: carried by the traces `run` and the moves make (a cheap move
  patches it with what it changed), built from the entries otherwise."
  [trace]
  (or (::latent trace)
      (let [v (latent-addresses trace)] {:addresses v :position (zipmap v (range))})))

(defn ^:no-doc ordered-latent-addresses [trace]
  ;; A tracked edit can patch the index out of program order.
  (or (when-not (::keyed-from trace) (get-in trace [::latent :addresses]))
      (latent-addresses trace)))

(defn- with-latent
  "`t` carrying its latent index, so the moves made from it do not rebuild
  it."
  [t]
  (if (or (::latent t) (not (map? t))) t (assoc t ::latent (latent-index t))))

(defn- patch-latent
  "`index` (of the trace `new` was updated from) for `new`, given the
  addresses the update `changed`: O(changed)."
  [index new changed]
  (reduce (fn [{:keys [addresses position] :as idx} a]
            (let [e (get-in new [:trace/entries a])
                  now? (and e (latent? (assoc e :address a)))
                  at (get position a)]
              (cond
                (and now? (nil? at))
                {:addresses (conj addresses a) :position (assoc position a (count addresses))}

                (and (not now?) at)
                ;; move the last address into the hole
                (let [last-i (dec (count addresses))
                      last-a (nth addresses last-i)]
                  {:addresses (pop (assoc addresses at last-a))
                   :position (cond-> (dissoc position a)
                               (not= a last-a) (assoc last-a at))})

                :else idx)))
          index changed))

(defn latent-count
  "How many latent sites `trace` has."
  [trace]
  (count (:addresses (latent-index trace))))

(defn- proposal-summary [{order :trace/order entries :trace/entries summary ::proposal-summary}]
  (when (and (identical? entries (:entries summary)) (identical? order (:order summary)))
    summary))

(defn- store-proposal-summary [trace latents choices joint]
  (cond-> (assoc trace ::proposal-summary {:entries (:trace/entries trace) :order (:trace/order trace)
                                           :choices choices :joint joint})
    (nil? (::latent trace))
    (assoc ::latent {:addresses latents :position (zipmap latents (range))})))

(defn ^:no-doc with-proposal-summary
  "Collect the score, choices and latent index an MH proposal needs in trace
  order. Reuse the summary while it still describes the same trace entries."
  [{order :trace/order entries :trace/entries :as trace}]
  (if (proposal-summary trace)
    trace
    (if-let [{:keys [latents choices joint]} (region/pending-summary trace)]
      (store-proposal-summary trace latents choices joint)
      (loop [addresses (seq order), latents (transient []), choices (transient {}), joint 0.0]
        (if addresses
          (let [a (first addresses)
                {:keys [site value note]} (get entries a)
                sample? (and (= choose-site site) (not (:observed? note)))
                score (:log-prob note)
                joint (if (or (= choose-site site) (= factor-site site))
                        (when (and (some? joint) (number? score)) (+ joint score))
                        joint)]
            (recur (next addresses)
                   (if (and sample? (not (:constrained? note))) (conj! latents a) latents)
                   (if sample? (assoc! choices a value) choices)
                   joint))
          (store-proposal-summary trace (persistent! latents) (persistent! choices) joint))))))

(defn choices
  "{address value} of the sample sites of `trace`."
  [{order :trace/order entries :trace/entries :as trace}]
  (or (:choices (proposal-summary trace))
      (into {} (keep (fn [address]
                       (let [entry (get entries address)]
                         (when (and (= choose-site (:site entry))
                                    (not (:observed? (:note entry))))
                           [address (:value entry)]))))
            order)))

(defn log-joint
  "log p(choices, observations) of `trace`: the sum of every entry's
  :log-prob."
  [{order :trace/order entries :trace/entries :as trace}]
  (or (:joint (proposal-summary trace))
      (reduce (fn [sum address]
                (let [{:keys [site note]} (get entries address)]
                  (if (or (= site choose-site) (= site factor-site))
                    (+ sum (:log-prob note))
                    sum)))
              0.0 order)))

(defn log-weight
  "The importance weight the world of `trace` accumulated."
  [trace]
  (or (region/pending-weight trace)
      (spindel/get-in-world (:trace/world trace) [:inference :log-weight]) 0.0))

;; =============================================================================
;; Metropolis-Hastings: replay plus accept
;; =============================================================================

(defn redraw-log-density
  "log of the density with which a replay draws `value` afresh at a site
  whose note is `note` (`decide-choose`): the site's own `:proposal` if it has
  one, else its law's draw density (a block's :sample), else its law. This is
  what a reverse move pays for a site it would have to draw."
  [note value]
  (if-let [q (:proposal note)]
    (dist/logpdf q value)
    (or (dist/-draw-logpdf (:dist note) value) (:log-prob note))))

(defn irreversible-redraw?
  "Whether `new` redrew a kept value (`:redrawn?`) that the reverse move
  would keep instead: the new value lies inside the OLD site's support and,
  for a law with no density, the OLD law is the new one (`dist/same-law?`),
  so the old state cannot be reached back. `old-by-address` maps addresses
  to `old`'s entries."
  [old-by-address new-entries]
  (boolean
   (some (fn [entry]
           (and (:redrawn? (:note entry))
                (when-let [was (get old-by-address (:address entry))]
                  (let [law (:dist (:note was))]
                    (and (dist/same-law? law (:dist (:note entry)))
                         (finite? (dist/logpdf law (:value entry))))))))
         new-entries)))

(defn- add-proposal
  "Accumulate a proposal in trace order. In both directions the NEW
  decision determines whether the site was kept or moved symmetrically."
  [total entry opposite forward?]
  (let [{:keys [note value]} entry
        decision (if forward? note (:note opposite))]
    (if (or (not (latent? entry)) (identical? note (:note opposite))
            (:kept? decision) (:symmetric? decision))
      total
      (+ total (cond
                 forward? (:log-proposal note)
                 (some? (:reverse-log-proposal decision)) (:reverse-log-proposal decision)
                 ;; A reverse move proposes its target from the prior by
                 ;; default. Other deleted sites use their replay proposal.
                 (:moved? decision) (redraw-log-density (dissoc note :proposal) value)
                 :else (redraw-log-density note value))))))

(defn- replay-log-ratio
  "Replay proposal and target terms. A bridge may use distinct source
  and destination scores for the same address."
  [old new log-selection from score changed old-score]
  (let [;; with `from`, only the suffix from the replayed address: everything
        ;; upstream is the same entries in both and cancels, so the ratio is
        ;; the same and costs the suffix, not the trace
        suffix (fn [t]
                 (loop [[a & more] (rseq (:trace/order t)) acc ()]
                   (if (nil? a)
                     (vec acc)
                     (let [e (get-in t [:trace/entries a])
                           acc (if (#{choose-site factor-site} (:site e)) (conj acc (assoc e :address a)) acc)]
                       (if (= a from) (vec acc) (recur more acc))))))
        only (fn [t]
               (into [] (keep (fn [a]
                                (let [e (get-in t [:trace/entries a])]
                                  (when (#{choose-site factor-site} (:site e))
                                    (assoc e :address a)))))
                     changed))
        old-entries (cond changed (only old) from (suffix old) :else (entries old))
        new-entries (cond changed (only new) from (suffix new) :else (entries new))
        log-joint (fn [es score] (transduce (map (or score (comp :log-prob :note))) + 0.0 es))
        old-by-address (into {} (map (juxt :address identity)) old-entries)
        new-by-address (into {} (map (juxt :address identity)) new-entries)
        forward (reduce #(add-proposal %1 %2 (get old-by-address (:address %2)) true) 0.0 new-entries)
        backward (reduce #(add-proposal %1 %2 (get new-by-address (:address %2)) false) 0.0 old-entries)]
    (if (irreversible-redraw? old-by-address new-entries)
      ##-Inf
      (+ (- (log-joint new-entries score) (log-joint old-entries old-score))
         (- backward forward)
         (- (log-selection new) (log-selection old))))))

(defn bridge-log-ratio
  "SMCP³ advances from the previous target extended by the actual draws
  between barriers. At those addresses the denominator contains q, never
  the provisional likelihood. Include the part before the first rewrite
  too, e.g. a factor followed by a proposed latent. Fresh and discarded
  replay draws are accounted for separately, exactly as for trace MH."
  [old new from previous-count]
  (let [segment (subvec (:trace/order old) previous-count)
        provisional (set segment)
        start (if (contains? provisional from) (first segment) from)
        source (fn [{:keys [address note] :as e}]
                 (cond
                   (not (contains? provisional address)) (:log-prob note)
                   (not (latent? e)) 0.0
                   :else (or (:log-proposal note) (:log-prob note))))]
    (replay-log-ratio old new (constantly 0.0) start nil nil source)))

(defn mh-log-ratio
  "Log acceptance ratio of moving from `old` to `new`, where `new` is `old`
  replayed from its earliest target with kept values elsewhere.

    log a = [log p(new) - log p(old)]
            + [log q(old | new) - log q(new | old)]
            + [log s(targets | new) - log s(targets | old)]

  q(new | old) is the density of everything `new` drew afresh; q(old | new) is
  the density of everything of `old` that `new` did not keep, which the
  reverse move would have to draw (from the prior, hence its :log-prob, or a
  block's :sample density). A
  symmetric move cancels on both sides. s is the probability of selecting the
  targets, `log-selection`; it differs between the traces when the move
  changed how many sites there are to select from.

  A kept value that fell out of its site's support is drawn again
  (`:redrawn?`). That is reversible only if the reverse move would redraw there
  too, i.e. if the new value is outside the OLD support; otherwise the reverse
  keeps it, the old state cannot be reached back, and the move is impossible.

  Entries upstream of the replayed address are the SAME entries in both
  traces and cancel everywhere. That relies on a fork sharing the notes of its
  source by reference, which holds for the in-process worlds a session forks
  and would not survive a serialized trace. With `from`, the replayed
  address, only the entries from it on are compared: the ratio is the same,
  and it costs the replayed suffix instead of the whole trace. `score`
  (fn [entry]) is an entry's log target (default its :log-prob), e.g.
  `tempered-score`. With `changed`, the addresses an update rewrote, added
  or removed (`changed-addresses`), only those are compared: every other
  entry is the same in both and cancels."
  ([old new log-selection] (mh-log-ratio old new log-selection nil))
  ([old new log-selection from] (mh-log-ratio old new log-selection from nil))
  ([old new log-selection from score] (mh-log-ratio old new log-selection from score nil))
  ([old new log-selection from score changed]
   (replay-log-ratio old new log-selection from score changed score)))

(defn- suffix-totals [t other start score forward?]
  ;; Detached evaluation emits only plain choices and rejects duplicate
  ;; addresses, so a suffix lookup cannot hit the shared prefix.
  (let [order (:trace/order t)
        entries (:trace/entries t)
        opposite (:trace/entries other)]
    (loop [i (long start) joint 0.0 proposal 0.0]
      (if (= i (count order))
        [joint proposal]
        (let [id (nth order i)
              entry (get entries id)]
          ;; Leave support changes to the generic irreversibility check.
          (when (and (= choose-site (:site entry)) (not (:redrawn? (:note entry))))
            (recur (inc i) (+ joint (double (score entry)))
                   (double (add-proposal proposal entry (get opposite id) forward?)))))))))

(defn- detached-ratio [old new log-selection]
  (when-let [start (region/suffix-start old new (::restart new))]
    (let [score (tempered-score 1.0)]
      (when-let [[before backward] (suffix-totals old new start score false)]
        (when-let [[after forward] (suffix-totals new old start score true)]
          (+ (- after before) (- backward forward)
             (- (log-selection new) (log-selection old))))))))

(defn changed-addresses
  "Addresses rewritten, added or removed. When the new trace lacks
  `:trace/removed`, scan the old address keys for deletions."
  [old new]
  (into (set (:trace/updated new))
        (or (:trace/removed new)
            (remove #(contains? (:trace/entries new) %) (keys (:trace/entries old))))))

(defn uniform-site
  "Select one latent site uniformly. A selection is
  {:targets #{address} :log-selection (fn [trace])}."
  [trace _iteration]
  {:targets #{(random/pick-uniformly (:addresses (latent-index trace)))}
   :log-selection (fn [t] (- (Math/log (double (latent-count t)))))})

(defn prior-draw
  "A policy `:draw` of a fresh value from a site's own distribution (the
  savepoint-level form of `foerster.proposal/prior`, for internal policies)."
  [sp _old-entry]
  (let [dist (:dist (:savepoint/payload sp))
        v (dist/draw dist)]
    {:value v :log-proposal (dist/draw-logpdf dist v)}))

(defn- replay-origin [t targets]
  (let [first-target (if (= 1 (count targets)) (first targets) (trace/earliest t targets))
        restart (region/restart t first-target)
        pending? (fn [address] (when-let [anchor (get-in t [:trace/entries address :savepoint])]
                                 (sp/anchor? anchor)))]
    (if (pending? restart) restart
        (last (filter pending? (take-while #(not= first-target %) (:trace/order t)))))))

(defn copy-complete
  "Fork a settled end-world without re-running its effects: a host fork of
  the world the trace ended in, owned by its session's root (so it outlives
  the trace it copies) and released with the session. The caller owns
  shared anchors and must keep every live population reachable until
  release."
  [t _opts]
  (pcps/async
   (when (or (not (contains? t :trace/result)) (:trace/pending t) (:trace/error t))
     (throw (ex-info "Only complete successful traces can be copied"
                     {:type ::incomplete-copy})))
   (let [s (:trace/session t)
         w (sp/fork-world! s (:trace/world t))]
     (assoc t :trace/world w ::latent (latent-index t)))))

(defn- inline-observation
  "An ordinary Normal score can run in the replay's current world turn.
  Other observations still reach the regular policy through a savepoint."
  [temperature state site {:keys [dist observed? value options]} _address]
  (when (and (= choose-site site) observed? (empty? options) (choice/standard-scoring?)
             (empty? (get-in state [:inference :interventions]))
             (instance? #?(:clj org.replikativ.foerster.dist.Normal :cljs dist/Normal) dist)
             #?(:clj (and (double? value) (double? (:mu dist)) (double? (:sigma dist)))
                :cljs (and (number? value) (number? (:mu dist)) (number? (:sigma dist)))))
    (let [decision (choice/observed dist value temperature)
          score (get-in decision [:note :log-prob])
          inference (:inference state)
          barrier (inc (or (:barriers inference) 0))
          updated (-> inference
                      (assoc :barriers barrier)
                      (update :log-weight (fnil + 0.0) score))]
      (-> decision
          (assoc-in [:note :barrier] barrier)
          (assoc :updates {:inference updated})))))

(defn- inline-observation-policy [move {:keys [until] :as opts}]
  (let [{:keys [interventions noise simulate-observed? temperature]} (policy-options move)]
    (when (and (original-policy? move)
               (nil? until)
               (or (identical? (:anchor? opts) anchor?)
                   (identical? (:anchor? opts) canonical-anchor?))
               (empty? interventions) (nil? noise) (not simulate-observed?)
               (or (nil? temperature) #?(:clj (double? temperature) :cljs (number? temperature))))
      (partial inline-observation temperature))))

(defn- replay-move
  "Rewrite `targets` by replaying from the latest anchor at or before the
  earliest of them. ::restart is the replayed address."
  [t targets move opts]
  (pcps/async
   (let [from (replay-origin t targets)
         anchor (or (:anchor? opts) (if (canonical? t) canonical-anchor? anchor?))
         run-opts (assoc (replay-opts opts) :anchor? anchor)
         inline (when (and (::inline-observations? opts) (not (::replay? opts)))
                  (inline-observation-policy move run-opts))
         ;; The world policy retains the authoritative proposal, including
         ;; its delayed trace. A certified scalar walk never reads that trace.
         local-options (if-let [walk (::walk opts)]
                         {:keep? true ::choice/walk [(first targets) walk]}
                         (policy-options move))
         region? (and (::regions? opts) (region/authorized? t) (nil? (:until opts))
                      (identical? anchor? anchor)
                      (not (::replay? opts))
                      (original-policy? move)
                      (region/policy-supported? local-options))
         local (when region? (region/candidate t from local-options (:seed opts)))
         finish (if (::proposal-summary? opts) with-proposal-summary with-latent)]
     (when-not from
       (throw (ex-info "No replay anchor precedes the requested sites"
                       {:type ::no-replay-origin :targets (vec targets)})))
     (assoc (finish
             (if local
               (dissoc local ::proposal-summary ::latent)
               (cond-> (pcps/await (stopping-replay
                                    (trace/replay t from (controlling move t region? local-options)
                                                  (cond-> run-opts inline (assoc :inline inline)))))
                 region? region/attach)))
            ::restart from))))

;; -----------------------------------------------------------------------------
;; Cheap moves in tracked regions (`foerster.tracked`)
;; -----------------------------------------------------------------------------

(def rebuild-every
  "After this many accepted cheap moves in a row (each forks the world of
  the one before), the next move rebuilds the tracked region by a replay
  from its start, which bounds the worlds' fork lineage."
  64)

(def ^:private cheap-move-options
  "The options of a move a cheap move can make (`policy-admits?`)."
  #{:keep? :constraints :draw :interventions :out-of-support :temperature})

(defn- prefix-intervention? [transform]
  (and (map? transform) (contains? transform :policy)))

(defn- policy-admits?
  "Whether `move`, a policy made by `policy`, decides every site a cheap move
  does not re-run as `t` has it, as a replay would: it keeps (`:keep?`), its
  options are among `cheap-move-options` at temperature 1, its `:draw` is
  made by `targeted` for some of `targets`, its constraints name targets or
  sites `t` holds constrained at the same value, and its interventions name
  targets and cannot read the trace prefix."
  [move t targets]
  (when-let [opts (when (original-policy? move) (policy-options move))]
    (and (:keep? opts)
         (every? cheap-move-options (keys opts))
         (let [draw (:draw opts)]
           (or (nil? draw)
               (and (original-function? draw ::draw-owner)
                    (every? targets (::targets (meta draw))))))
         (let [beta (:temperature opts)] (or (nil? beta) (== 1.0 beta)))
         (every? (fn [[a v]]
                   (or (contains? targets a)
                       (let [e (get-in t [:trace/entries a])]
                         (and e (:constrained? (:note e)) (= v (:value e))))))
                 (:constraints opts))
         (every? (fn [[k transform]]
                   (and (not (fn? k)) (contains? targets k)
                        (not (prefix-intervention? transform))))
                 (:interventions opts)))))

(defonce ^:private told-ineligible (atom false))

(defn- keyed-eligible?
  "Whether `targets` of `t` can be rewritten by re-running the frames that
  hold them (`keyed-update`) instead of a replay."
  [t targets move opts]
  (let [entries (:trace/entries t)
        w (:trace/world t)]
    (when (and w (seq targets) (not (::replay? opts))
               (every? #(contains? (get entries %) ::tracked/frame) targets))
      (let [st (try (spindel/world-state w)
                    (catch #?(:clj Exception :cljs :default) e
                      ;; a released world has no state: nothing to move in place
                      (if (lt/released? e) nil (throw e))))
            l (get-in st tracked/ledger-path)
            ok? (and l
                     (contains? t :trace/result) (not (:trace/pending t)) (not (:trace/error t))
                     (not (:until opts))
                     (= 1 (:tracked l)) (:tail? l) (:delivered? l)
                     (= (:end-n l) (count (:trace/order t)))
                     ;; from an impossible state a replay rejects every move
                     ;; (−∞ − −∞); the changed entries alone would not
                     (not (== ##-Inf (get-in st [:inference :log-weight] 0.0)))
                     (zero? (get-in l [:weight :ninf] 0))
                     (not-any? prefix-intervention? (vals (get-in st [:inference :interventions])))
                     (tracked/same-user-state? (:user l) st)
                     (< (:depth l 0) (or (::rebuild-every opts) rebuild-every))
                     (every? #(tracked/frame-ref l (get-in entries [% ::tracked/frame])) targets)
                     (policy-admits? move t (set targets)))]
        (when (and (not ok?) (not (:tail? l)) (compare-and-set! told-ineligible false true))
          (log/debug :foerster/tracked-ineligible
                     {:note "a tracked region outside tracked-model: its moves replay the region"}))
        ok?))))

(defn- stop? [e]
  (or (lt/stopping? e) (lt/released? e)))

(defn- keyed-update
  "Rewrite `targets`, tracked sites of the complete trace `t`, in a fork of
  its world: the frames holding them re-run (`rerun!`) under `move`, and
  everything depending on their results re-runs as the engine propagates
  it, until the region's root has settled. Resolves the new trace, with
  ::changed (the addresses recorded again or retracted), or ::aborted when
  the move changed a key set (it is then replayed)."
  [t targets move opts]
  (fn [resolve reject]
    (let [resolve (sp/off-world resolve)
          reject (sp/off-world reject)
          targets (set targets)
          s (:trace/session t)
          w (:trace/world t)
          entries (:trace/entries t)
          w' (volatile! nil)
          give-back! #(when-let [x @w'] (sp/release-world! s x))]
      (try
        (let [l (spindel/get-in-world w tracked/ledger-path)
              ;; reserved before the fork: a session that starts closing
              ;; between the two refuses the fork, not the seed
              seed (or (:seed opts) (sp/next-seed! s w ::keyed-update))
              child (sp/fork-world! s w)
              _ (vreset! w' child)
              finish
              (fn [[v err?]]
                (try
                  (cond
                    (and err? (stop? v)) (do (give-back!) (reject v))

                    ;; a changed key set, or a move that is not what a
                    ;; replay would make: the move is replayed instead
                    (let [cl (tracked/ledger child)
                          changed (:changed cl)
                          es (spindel/get-in-world child [:savepoint/trace :trace/entries])]
                      (or (:aborted cl)
                          (and (not err?)
                               (or
                                ;; every target was decided again (a frame
                                ;; that did not re-run holds a stale ref)
                                (not (every? #(contains? changed %) targets))
                                ;; the move's :draw decided only targets
                                (some #(and (not (contains? targets %))
                                            (:moved? (:note (get es %))))
                                      changed)))))
                    (do (give-back!) (resolve ::aborted))

                    (and @tracked/check-repeat-safety
                         (not (tracked/same-user-state? (:user l) (spindel/world-state child))))
                    (do (give-back!)
                        (reject (ex-info "Re-running the tracked region changed world state: its body is not repeat-safe"
                                         {:type ::tracked/not-repeat-safe})))

                    :else
                    (let [changed (when-not err? (tracked/apply-batch! child))
                          _ (when-not err? (tracked/settle! child))
                          trace (or (spindel/get-in-world child [:savepoint/trace]) {:trace/entries {} :trace/order []})
                          t' (assoc trace :trace/world child :trace/session s ::keyed-from entries)]
                      (resolve (if err?
                                 (assoc t' :trace/error v)
                                 (assoc t' :trace/result v ::changed changed
                                        ::latent (patch-latent (latent-index t) t' changed))))))
                  (catch #?(:clj Throwable :cljs :default) e
                    (if (stop? e)
                      (do (give-back!) (reject e))
                      ;; e.g. a duplicate address the move created
                      (resolve (assoc (or (spindel/get-in-world child [:savepoint/trace]) {})
                                      :trace/world child :trace/session s ::keyed-from entries
                                      :trace/error e))))))]
          (spindel/swap-world! child
                               (fn [st]
                                 (cond-> (update-in st tracked/ledger-path tracked/begin-cheap move entries)
                                   seed (assoc :savepoint/seed seed))))
          (doseq [f (distinct (map #(get-in entries [% ::tracked/frame]) targets))]
            (spindel/rerun! (spindel/resolve-ref child (tracked/frame-ref l f))))
          (spindel/value-async (spindel/resolve-ref child (:root l))
                               (let [k (sp/off-world finish)] (fn [v err?] (k [v err?])))))
        (catch #?(:clj Throwable :cljs :default) e
          (give-back!)
          (reject e))))))

(defn reexecute
  "Rewrite selected sites. Tracked sites of a complete trace of a
  `tracked/tracked-model` re-run the computations that hold them, in a fork
  of the trace's world (`keyed-update`): the result carries ::changed, the
  addresses recorded again or retracted. Every other rewrite replays from
  the latest anchor at or before the earliest target; ::restart is the
  replayed address. `::replay? true` forces ordinary world replay, including
  publication of prepared observations, for comparison with optimized moves."
  [t targets move opts]
  (pcps/async
   (when-let [missing (seq (remove #(contains? (:trace/entries t) %) targets))]
     (throw (ex-info "A rewrite targets absent sites" {:type ::unknown-target :addresses (vec missing)})))
   (if (keyed-eligible? t targets move opts)
     (let [t' (pcps/await (keyed-update t targets move opts))]
       (if (= ::aborted t')
         (pcps/await (replay-move t targets move opts))
         t'))
     (pcps/await (replay-move t targets move opts)))))

(defn- cheap-of?
  "Whether `t'` is a cheap move of `t` (`keyed-update`)."
  [t' t]
  (identical? (::keyed-from t') (:trace/entries t)))

(defn release-against!
  "Gives back what `loser` holds that `keeper` does not (`trace/release!`).
  When one is a cheap move of the other, every anchor of the loser is the
  keeper's, so only its world goes."
  [loser keeper]
  (cond
    (region/same-basis? loser keeper) nil
    (or (cheap-of? loser keeper) (cheap-of? keeper loser))
    (let [s (:trace/session loser) w (:trace/world loser)]
      (when (and s w (not (identical? w (:trace/world keeper))))
        (sp/release-world! s w))
      nil)
    :else (trace/release! loser keeper)))

(defn mh-step
  "One MH move: anchored replay from the earliest target. :select / :propose / :constraints / :temperature
  retain their usual meaning. :keep-old? and :shared-anchors? are ownership
  policies; :until denotes an anchored replay frontier."
  ([t] (mh-step t nil))
  ([t {:keys [select propose iteration constraints policy-options temperature keep-old? shared-anchors? until]
       :or {select uniform-site propose proposal/prior iteration 0} :as opts}]
   (pcps/async
    (let [{:keys [targets log-selection]}
          (when (or until (pos? (latent-count t)))
            (random/in-world-stream (:trace/world t) [::select iteration] #(select t iteration)))]
      (if-not (seq targets)
        {:trace t :accepted? false :log-ratio 0.0}
        (let [seed (when-let [seed (sp/seed (:trace/world t))] (sp/derive-seed seed ::move iteration))
              local? (and (region/authorized? t) (proposal/scalar-walk? propose)
                          (not (or until keep-old? shared-anchors? temperature constraints policy-options
                                   (::replay? opts) (:anchor? opts)))
                          (identical? select uniform-site))
              move (policy (cond-> (assoc policy-options :keep? true
                                          :constraints (merge (:constraints policy-options) constraints)
                                          :draw (targeted targets propose))
                             (some? temperature) (assoc :temperature temperature)))
              proposed (pcps/await
                        (reexecute t targets move
                                   (cond-> (assoc (select-keys opts [:until :anchor? ::replay? ::rebuild-every])
                                                  ::inline-observations? true)
                                     local? (assoc ::walk propose ::regions? true ::proposal-summary? true)
                                     seed (assoc :seed seed))))]
          (try
            (let [ratio (if (or (:trace/error proposed) (and until (not (:trace/pending proposed))))
                          ##-Inf
                          (or (when local? (region/walk-ratio t proposed (first targets)))
                              (when (and local? (nil? (::changed proposed)))
                                (detached-ratio t proposed log-selection))
                              (mh-log-ratio t proposed log-selection (::restart proposed)
                                            (tempered-score (target-temperature opts))
                                            (::changed proposed))))
                  accept? (and (not (#?(:clj Double/isNaN :cljs js/isNaN) ratio))
                               (or (>= ratio 0.0)
                                   (random/with-stream* (or (region/pending-seed proposed) (sp/seed (:trace/world proposed)))
                                     ::accept #(random/accept-log? ratio))))
                  proposed (if (and local? accept?) (region/accept! proposed) proposed)]
              (cond
                (not accept?) (release-against! proposed t)
                keep-old? nil
                shared-anchors? (do (when-let [pending (:trace/pending t)]
                                      (when (sp/pending? pending) (sp/abandon! pending)))
                                    (sp/release-world! (:trace/session t) (:trace/world t)))
                :else (release-against! t proposed))
              {:trace (if accept? proposed t) :accepted? accept? :log-ratio ratio})
            (catch #?(:clj Throwable :cljs :default) error
              (owner/reclaim! [proposed] [t])
              (throw error)))))))))

(defn update-step
  "Incremental-aware MH, also used by the ordinary shared transition path."
  ([t] (mh-step t))
  ([t opts] (mh-step t opts)))

(defn- entry-shape [e]
  [(:site e) (select-keys (:note e) [:observed? :constrained? :intervened? :deterministic?])])

(defn- gibbs-shape [t]
  (into {} (map (fn [[a e]] [a (entry-shape e)])) (:trace/entries t)))

(defn- cheap-gibbs-violation?
  "For a cheap candidate `x` of `t` (`keyed-update`), the structure check of
  `update-gibbs` over the addresses it changed: none added or removed, the
  same sites, and every latent but `address` keeps its value, not redrawn."
  [t x address]
  (some (fn [a]
          (let [o (get-in t [:trace/entries a])
                n (get-in x [:trace/entries a])]
            (or (nil? o) (nil? n)
                (not= (entry-shape o) (entry-shape n))
                (and (not= a address) (latent? o)
                     (or (not= (:value o) (:value n)) (:redrawn? (:note n)))))))
        (::changed x)))

(defn- changed-increment
  "Σ score(new) − score(old) over the addresses cheap candidate `x` changed:
  every other entry is the same in both and cancels."
  [t x score]
  (transduce (map (fn [a]
                    (let [s (fn [tr] (let [e (get-in tr [:trace/entries a])]
                                       (if (#{choose-site factor-site} (:site e)) (score e) 0.0)))]
                      (- (s x) (s t)))))
             + 0.0 (::changed x)))

(defn update-gibbs
  "Exact finite-support Gibbs on complete traces with fixed site structure.
  Every other latent must stay fixed with no auxiliary redraws. Candidates
  violating this contract are refused; they are not an approximate Gibbs move.
  :temperature, target policy and ownership follow mh-step."
  ([t address] (update-gibbs t address nil))
  ([t address {:keys [iteration constraints policy-options keep-old?] :as opts
               :or {iteration 0}}]
   (pcps/async
    (let [temperature (target-temperature opts)
          entry (get-in t [:trace/entries address])
          current (:value entry)
          _ (when-not (latent? entry)
              (throw (ex-info "Gibbs targets an unconstrained latent site"
                              {:type ::gibbs-fixed-site :address address})))
          _ (when-not (and (number? temperature) (<= 0.0 temperature 1.0))
              (throw (ex-info "Gibbs temperature must be in [0,1]" {:type ::gibbs-invalid-score})))
          values (vec (dist/support (get-in entry [:note :dist])))
          score (tempered-score temperature)
          total (fn [x] (transduce (map score) + 0.0 (entries x)))
          old-total (total t)
          ;; whole-trace structure, for candidates that were replayed
          shape (delay (gibbs-shape t))
          others (delay (dissoc (into {} (map (juxt :address :value)) (filter latent? (entries t))) address))
          candidates (atom [])]
      (when (or (:trace/pending t) (:trace/error t) (not (contains? t :trace/result)))
        (throw (ex-info "Gibbs requires a complete successful trace" {:type ::gibbs-frontier})))
      (when-not (and (latent? entry) (not (contains? (merge (:constraints policy-options) constraints) address)))
        (throw (ex-info "Gibbs targets an unconstrained latent site" {:type ::gibbs-fixed-site :address address})))
      (when-not (and (seq values) (some #(= current %) values))
        (throw (ex-info "Gibbs needs finite support containing the current value" {:type ::infinite-support :address address})))
      (when-not (and (number? temperature) (<= 0.0 temperature 1.0) (finite? old-total))
        (throw (ex-info "Gibbs requires a finite current target score and temperature in [0,1]"
                        {:type ::gibbs-invalid-score :temperature temperature})))
      (try
        (loop [remaining (seq (map-indexed vector values))]
          (when-let [[i value] (first remaining)]
            (when-not (= value current)
              (let [move (policy (assoc policy-options :keep? true :temperature temperature
                                        :constraints (merge (:constraints policy-options) constraints)
                                        :draw (targeted #{address} (fn [_ _] {:value value :symmetric? true}))))
                    next (pcps/await (reexecute t #{address} move
                                                (assoc (select-keys opts [::replay?])
                                                       :seed (sp/derive-seed (sp/seed (:trace/world t)) [::gibbs iteration] i))))]
                (swap! candidates conj [value next])
                (when (or (:trace/error next) (not= value (get-in next [:trace/entries address :value]))
                          (if (cheap-of? next t)
                            (cheap-gibbs-violation? t next address)
                            (or (not= @shape (gibbs-shape next))
                                (some (fn [[a v]] (or (not= v (get-in next [:trace/entries a :value]))
                                                      (get-in next [:trace/entries a :note :redrawn?])))
                                      @others))))
                  (throw (ex-info "Gibbs requires fixed site structure and unchanged auxiliary choices"
                                  {:type ::gibbs-structure :address address})))))
            (recur (next remaining))))
        (let [options (into [[current t]] @candidates)
              increments (into [0.0]
                               (map (fn [[_ x]] (if (cheap-of? x t)
                                                  (changed-increment t x score)
                                                  (- (total x) old-total))))
                               (rest options))
              _ (when-not (every? #(and (number? %) (not (#?(:clj Double/isNaN :cljs js/isNaN) %)) (not= ##Inf %)) increments)
                  (throw (ex-info "Gibbs candidate scores are invalid" {:type ::gibbs-invalid-score})))
              selected (random/in-world-stream (:trace/world t) [::gibbs iteration]
                                               #(weights/sample-categorical (weights/normalize-log-weights increments)))
              [value chosen] (nth options selected)
              live (cond-> [chosen] keep-old? (conj t))]
          (owner/reclaim! (mapv second options) live)
          {:trace chosen :value value :log-weights (zipmap (map first options) increments)
           :accepted? true :moves 1 :accepted-moves 1})
        (catch #?(:clj Throwable :cljs :default) error
          (owner/reclaim! (mapv second @candidates) [t])
          (throw error)))))))

(defn mh-chain
  "`n` Metropolis-Hastings moves from `trace`; `opts` as for `mh-step`.
  Returns a CPS operation resolving {:trace final :moves m :accepted k}: of
  the m moves made, k were accepted. `:on-step` (fn [step-result]) sees every
  step. `:step` (fn [trace opts]) -> CPS resolving a step result replaces
  `mh-step` (e.g. `foerster.moves.hmc/within-gibbs`); a step that makes several
  moves reports `:moves` and `:accepted-moves`, otherwise it is one move,
  accepted when `:accepted?`. A move's randomness is keyed by its number in
  the trace's world, so the moves made from one world need distinct numbers:
  :iteration-stride (default 1) reserves that many RNG indices per outer
  iteration, for composed transitions. They are numbered from
  `:first-iteration`, or — when it is not given —
  from a counter the world keeps, so calling `mh-chain` again on the same
  trace (after a rejection, the world is the same) draws afresh."
  ([trace n] (mh-chain trace n nil))
  ([trace n {:keys [on-step first-iteration iteration-stride] move :step
             :or {move mh-step iteration-stride 1} :as opts}]
   (pcps/async
    (let [span (* n iteration-stride)
          first-iteration (or first-iteration
                              (- (get-in (spindel/update-in-world! (:trace/world trace) [:inference ::chain-moves] #(+ (or % 0) span)) [:inference ::chain-moves])
                                 span))]
      (loop [current trace, i 0, moves 0, accepted 0]
        (if (= i n)
          {:trace current :moves moves :accepted accepted}
          (let [{:keys [accepted?] next-trace :trace :as result}
                (pcps/await (move current (assoc opts :iteration (+ first-iteration (* i iteration-stride)))))]
            (when on-step (on-step result))
            (recur next-trace (inc i)
                   (+ moves (:moves result 1))
                   (+ accepted (:accepted-moves result (if accepted? 1 0)))))))))))

(defn- legacy-entry
  "A trace entry in the legacy shape, or nil for a site that has none (a
  factor)."
  [{:keys [site value note]}]
  (condp = site
    choose-site {:value value
                 :distribution (:dist note)
                 :log-prob (:log-prob note)
                 :observed? (boolean (:observed? note))}
    deterministic-site {:value value :deterministic? true}
    nil))

(defn- legacy-entries
  "A transducer from addresses of `trace` to [address legacy-entry] pairs."
  [trace]
  (let [entries (:trace/entries trace)]
    (keep (fn [address]
            (when-let [e (legacy-entry (get entries address))]
              [address e])))))

(defn legacy-trace
  "`trace` in the legacy shape of a particle's trace (`[:inference :trace]`):
  {address {:value :distribution :log-prob :observed?}}, and
  {address {:value :deterministic? true}} for deterministic sites."
  [trace]
  (into {} (legacy-entries trace) (:trace/order trace)))

(defn world-legacy-trace
  "`legacy-trace` of the savepoint trace `world` has recorded so far, kept up
  to date incrementally in the world itself: a run that asks at every site
  converts each entry once instead of the whole trace each time. The cache
  forks with the world, as the trace does; it is rebuilt if the trace no
  longer extends the order it was built from. It assumes entries are only
  appended, as in a forward run (the site kernels of `kernel-infer`); a
  replay that rewrites entries in place must use `legacy-trace`."
  [world]
  (let [trace (spindel/get-in-world world [:savepoint/trace])
        order (vec (:trace/order trace))
        {:keys [n last-address legacy]} (spindel/get-in-world world [:inference ::legacy-cache])
        extends? (and n (<= n (count order))
                      (or (zero? n) (= last-address (nth order (dec n)))))
        legacy (if extends?
                 (into legacy (legacy-entries trace) (subvec order n))
                 (legacy-trace trace))]
    (spindel/update-in-world! world [:inference ::legacy-cache]
                              (constantly {:n (count order) :last-address (peek order) :legacy legacy}))
    legacy))

;; A read-only map equal to `(legacy-trace trace)` that converts on demand: a
;; lookup by address converts that entry alone, and anything that walks the
;; map (count, seq, reduce, equality, assoc) converts the whole trace once.
#?(:clj
   (deftype LegacyTraceView [entries trace realized _meta]
     clojure.lang.IPersistentMap
     (assoc [_ k v] (assoc @realized k v))
     (assocEx [_ k v] (.assocEx ^clojure.lang.IPersistentMap @realized k v))
     (without [_ k] (dissoc @realized k))
     (containsKey [_ k] (some? (legacy-entry (get entries k))))
     (entryAt [_ k] (when-let [e (legacy-entry (get entries k))]
                      (clojure.lang.MapEntry/create k e)))
     (count [_] (count @realized))
     (cons [_ o] (conj @realized o))
     (empty [_] {})
     (equiv [_ o] (.equiv ^clojure.lang.IPersistentCollection @realized o))
     (seq [_] (seq @realized))
     (iterator [_] (.iterator ^Iterable @realized))

     clojure.lang.ILookup
     (valAt [_ k] (legacy-entry (get entries k)))
     (valAt [_ k not-found] (if-let [e (legacy-entry (get entries k))] e not-found))

     clojure.lang.IFn
     (invoke [this k] (.valAt this k))
     (invoke [this k not-found] (.valAt this k not-found))
     (applyTo [this args] (clojure.lang.AFn/applyToHelper this args))

     clojure.lang.IKVReduce
     (kvreduce [_ f init] (reduce-kv f init @realized))
     clojure.lang.IHashEq
     (hasheq [_] (hash @realized))
     clojure.lang.MapEquivalence
     clojure.lang.Counted
     clojure.lang.IObj
     (meta [_] _meta)
     (withMeta [_ m] (LegacyTraceView. entries trace realized m))

     java.util.Map
     (size [_] (count @realized))
     (isEmpty [_] (empty? @realized))
     (containsValue [_ v] (.containsValue ^java.util.Map @realized v))
     (get [this k] (.valAt this k))
     (put [_ _ _] (throw (UnsupportedOperationException.)))
     (remove [_ _] (throw (UnsupportedOperationException.)))
     (putAll [_ _] (throw (UnsupportedOperationException.)))
     (clear [_] (throw (UnsupportedOperationException.)))
     (keySet [_] (.keySet ^java.util.Map @realized))
     (values [_] (.values ^java.util.Map @realized))
     (entrySet [_] (.entrySet ^java.util.Map @realized))

     Object
     (hashCode [_] (.hashCode ^Object @realized))
     (equals [_ o] (.equals ^Object @realized o))
     (toString [_] (str @realized)))

   :cljs
   (deftype LegacyTraceView [entries trace realized _meta]
     ILookup
     (-lookup [_ k] (legacy-entry (get entries k)))
     (-lookup [_ k not-found] (if-let [e (legacy-entry (get entries k))] e not-found))
     IAssociative
     (-contains-key? [_ k] (some? (legacy-entry (get entries k))))
     (-assoc [_ k v] (assoc @realized k v))
     IFind
     (-find [_ k] (when-let [e (legacy-entry (get entries k))] (MapEntry. k e nil)))
     IMap
     (-dissoc [_ k] (dissoc @realized k))
     ICounted
     (-count [_] (count @realized))
     ISeqable
     (-seq [_] (seq @realized))
     ICollection
     (-conj [_ o] (conj @realized o))
     IEmptyableCollection
     (-empty [_] {})
     IEquiv
     (-equiv [_ o] (= @realized o))
     IHash
     (-hash [_] (hash @realized))
     IKVReduce
     (-kv-reduce [_ f init] (reduce-kv f init @realized))
     IIterable
     (-iterator [_] (-iterator @realized))
     IFn
     (-invoke [this k] (-lookup this k))
     (-invoke [this k not-found] (-lookup this k not-found))
     IMeta
     (-meta [_] _meta)
     IWithMeta
     (-with-meta [_ m] (LegacyTraceView. entries trace realized m))
     IPrintWithWriter
     (-pr-writer [_ w opts] (-pr-writer @realized w opts))))

#?(:clj
   (defmethod print-method LegacyTraceView [^LegacyTraceView v ^java.io.Writer w]
     (print-method @(.-realized v) w)))

(defn legacy-trace-view
  "A map equal to `(legacy-trace trace)` that is converted on demand: a lookup
  by address costs that entry alone, so reading a particle's latest sites
  does not convert its whole history. Anything that walks it converts the
  whole trace once."
  [trace]
  (LegacyTraceView. (:trace/entries trace) trace (delay (legacy-trace trace)) nil))
