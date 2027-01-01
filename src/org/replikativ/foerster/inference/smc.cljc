(ns org.replikativ.foerster.inference.smc
  "Sequential Monte Carlo as a savepoint handler.

  The program runs once in a session. The first savepoint it reaches is
  forked into N worlds, one per particle; every sample site is decided by
  the scoring policy of `foerster.runtime.trace` and recorded in its world's trace;
  every observe is scored and then PARKED — its savepoint left pending. When
  every particle is parked or has returned, the population is resampled
  (when its ESS is below the threshold, folding the log mean weight into the
  evidence): the parked savepoints of the chosen ancestors are forked into
  the next generation's worlds, the old ones are abandoned, and the new ones
  resume. An ancestor chosen once goes on in its own world instead. A
  particle that returned early is carried along with its final weight. No
  coordinator, no barrier thread: the barrier is the arrival of the last
  particle.

  Worlds are forks of savepoints, so particles are frozen, coherent worlds
  (see docs/forking.md) and inherit whatever world state the program holds."
  (:require [is.simm.partial-cps.async :as pcps]
            [org.replikativ.foerster.runtime.async :as async]
            [org.replikativ.foerster.runtime.lifetime :as lt]
            [org.replikativ.foerster.runtime.scope :as scope]
            [org.replikativ.foerster.runtime.cursor :as cursor]
            [org.replikativ.foerster.moves.transport :as transport]
            [org.replikativ.foerster.moves.transform :as transform]
            [org.replikativ.spindel.savepoint :as sp]
            [org.replikativ.foerster.runtime.execution :as execution]
            [org.replikativ.spindel.core :as spindel]
            [org.replikativ.spindel.trace :as trace]
            [org.replikativ.foerster.runtime.trace :as itrace]
            [org.replikativ.foerster.tracked :as tracked]
            [org.replikativ.foerster.analysis.derive :as derive]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.foerster.weights :as weights]
            [org.replikativ.foerster.contract :as contract]
            [org.replikativ.foerster.proposal :as proposal]
            [org.replikativ.foerster.moves.kernel :as k]
            [org.replikativ.foerster.moves.transition :as transition]
            [org.replikativ.foerster.moves.pair :as pair]
            [org.replikativ.foerster.inference.particle-mcmc :as pmcmc]
            [org.replikativ.foerster.random :as random]
            [org.replikativ.foerster.dist :as dist]
            [replikativ.logging :as log]))

(def start-site
  "The site of a savepoint a program publishes before anything else when each
  particle must run it from its start: a program whose effects are random
  without a sample site (a model call, a tool) must not share its prefix.
  Otherwise the prefix up to the first random choice runs once and is
  forked."
  ::start)

(defn- slot-of [world] (spindel/get-in-world world [:inference :slot]))
(defn- weight-of [world] (or (spindel/get-in-world world [:inference :log-weight]) 0.0))

(defn sample-of
  "The measure's particle for a world that returned `result`. A particle of a
  canonical world also carries `:world-id`. A particle
  still waiting at a barrier (`waiting?`) carries a view of its trace that
  converts on demand: a stream's step measure is built at every push, and
  converting each particle's whole history there made a push cost grow with
  the stream's length."
  ([world result] (sample-of world result false))
  ([world result waiting?]
   (let [t (spindel/get-in-world world [:savepoint/trace])]
     (cond-> (m/sample-particle result (if waiting? (itrace/legacy-trace-view t) (itrace/legacy-trace t)))
       (spindel/get-in-world world [:inference :canonical?]) (assoc :world-id world)))))

(defn- decide!
  "Decide `sp` under `policy` and record it in its world's trace, with
  `anchor` (a pending fork of `sp`, or nil). Returns the decision. At the
  start of a tracked region `policy`, the one this particle runs with,
  becomes the region's controller (`tracked/install-controller!`)."
  ([policy sp] (decide! policy sp nil))
  ([policy sp anchor]
   (let [decision (policy sp nil)]
     (when (= tracked/tracked-site (:savepoint/site sp))
       (tracked/install-controller! (:savepoint/world sp) {:policy policy}))
     (trace/record! (:savepoint/world sp) sp decision anchor)
     decision)))

;; -----------------------------------------------------------------------------
;; Resample-move: anchors and moves
;; -----------------------------------------------------------------------------
;;
;; With `:anchors`, a particle keeps an anchor (a pending fork, `spindel.trace`)
;; at the latent sites the policy names; with `:rejuvenate`, every particle
;; resampled at barrier k then makes Metropolis-Hastings moves that replay
;; from an anchor up to its k-th barrier (`trace/replay :until`), so each move
;; leaves the target — the program up to its k-th observation — invariant and
;; the weights (equal after resampling) unchanged. Siblings share their
;; ancestor's anchors, so anchors are released by reachability at barriers,
;; not by the traces that lose a move.

(defn- anchor-predicate
  "(fn [sp]) whether a particle anchors a latent site, for `:anchors`: `:all`,
  `{:lag L}` (every latent site; the last L barriers' are kept), a set of
  addresses, or a predicate of the savepoint."
  [anchors]
  (when anchors
    (let [chosen (cond
                   (or (= :all anchors) (map? anchors)) (constantly true)
                   (set? anchors) #(contains? anchors (:savepoint/address %))
                   (fn? anchors) anchors
                   :else (throw (ex-info "Unknown :anchors" {:type ::invalid-anchors
                                                             :anchors anchors})))]
      (fn [sp]
        (and (itrace/anchor? sp) (not (itrace/barrier-site? sp)) (boolean (chosen sp)))))))

(defn- window-entries
  "The entries of `trace` (with :address) a move may target when the trace
  stands at barrier `k`: every latent entry, or with `lag` those at
  barrier index ≥ k − lag, found from the end so the cost is the window's."
  [trace k lag]
  (let [by-address (:trace/entries trace)
        entry-of (fn [a] (assoc (get by-address a) :address a))]
    (if lag
      (loop [[a & more] (rseq (:trace/order trace)) acc []]
        (if-not a
          acc
          (let [e (entry-of a)
                b (:barrier (:note e))]
            (cond
              (and b (< b (- k lag))) acc
              :else (recur more (conj acc e))))))
      (mapv entry-of (:trace/order trace)))))

(defn- movable
  "Addresses a rejuvenation move may target: latent entries in the window
  that hold an anchor. The same rule on both traces of a move, so
  the reverse selection is scored alike."
  [trace k lag]
  (into [] (comp (filter itrace/latent?)
                 ;; decided by the trace alone: an anchor in a live window is
                 ;; never abandoned, and a replay from a dead one fails loudly
                 (filter :savepoint)
                 (map :address))
        (rseq (window-entries trace k lag))))

(defn- anchors-of
  "{anchor-id anchor} of the entries of `trace` in its window."
  [trace k lag]
  (into {} (keep (fn [e] (when-let [a (:savepoint e)] [(trace/anchor-id a) a])))
        (window-entries trace k lag)))

(defn- until-barrier
  "The `:until` of a replay that stops at the particle's k-th barrier."
  [k]
  (fn [s] (and (itrace/barrier-site? s)
               (= k (spindel/get-in-world (:savepoint/world s) [:inference :barriers])))))

(defn- particle-trace [session world]
  (assoc (spindel/get-in-world world [:savepoint/trace]) :trace/world world :trace/session session))

(defn- constrained-values
  "{address value} of the constrained entries of `trace` (stream data, the
  policy's constraints): what every move must keep."
  [trace]
  (into {} (keep (fn [[a e]] (when (:constrained? (:note e)) [a (:value e)])))
        (:trace/entries trace)))

;; Inline dispatch keeps resumed particles on this thread; spreading them over
;; the executor's threads is what runs a population on several cores.
(defn- resume-all!
  "Resume each [savepoint value] of `pairs`, spread over the threads of the
  first savepoint's world's executor (`executor/spread!`); a resume that
  throws goes to `fail!`."
  [pairs fail!]
  (let [pairs (vec pairs)]
    (when (seq pairs)
      (execution/spread! nil (count pairs)
                         (fn [i] (try (let [[sp value] (nth pairs i)] (sp/resume! sp value))
                                      (catch #?(:clj Throwable :cljs :default) e (fail! e))))))))

(defn- all-forked
  "Fork each of `sps` (a vector) into a world; resolves the child savepoints
  in order. The forks are issued together and counted in, not chained: a
  fork may resolve inline, and a chain of a few hundred would exhaust the
  stack."
  [fork! sps]
  (fn [resolve reject]
    (let [n (count sps)
          children (object-array n)
          remaining (atom n)
          failed? (atom false)]
      (if (zero? n)
        (resolve [])
        (dotimes [i n]
          ((async/now fork! (nth sps i))
           (fn [child]
             (aset children i (itrace/inherit-decision! (nth sps i) child))
             (when (zero? (swap! remaining dec))
               (resolve (vec children))))
           (fn [e] (when (compare-and-set! failed? false true) (reject e)))))))))

(defn- all-copied
  "Copy each distinct savepoint of `sps` (a vector) as many times as it
  occurs with `org.replikativ.spindel.savepoint/copy!`. Resolves the copies
  in `sps`' order. Copying is synchronous."
  [sps]
  (fn [resolve reject]
    (try
      (let [by-world (group-by :savepoint/world sps)
            copies (into {}
                         (map (fn [[id group]]
                                (let [out (volatile! nil)]
                                  ((async/now sp/copy! (first group) (count group))
                                   #(vreset! out [:ok %]) #(vreset! out [:error %]))
                                  (case (first @out)
                                    :ok [id (mapv #(itrace/inherit-decision! (first group) %) (second @out))]
                                    :error (throw (second @out))
                                    (throw (ex-info "A copy did not settle synchronously"
                                                    {:type ::asynchronous-copy}))))))
                         by-world)
            taken (volatile! {})]
        (resolve (mapv (fn [sp]
                         (let [id (:savepoint/world sp)
                               i (get (vswap! taken update id (fnil inc 0)) id)]
                           (nth (get copies id) (dec i))))
                       sps)))
      (catch #?(:clj Throwable :cljs :default) e (reject e)))))

(defn- retained-policy
  "The policy of the retained particle: the caller's `policy` (its
  constraints, interventions, temperature), except that a sample site whose
  address `retained` holds takes that value, weighed by the density an
  ordinary particle draws it with — the site's `:proposal`, a block's
  `:sample`, or its prior — so the retained particle is weighted as the
  others are. A policy with its own `:draw` cannot be, and is refused."
  [retained policy]
  (let [opts (if policy
               (or (itrace/policy-options policy)
                   (throw (ex-info "Conditional SMC (:retained) needs a policy made by foerster.runtime.trace/policy"
                                   {:type ::opaque-policy})))
               {})]
    (when (:draw opts)
      (throw (ex-info "Conditional SMC (:retained) cannot weigh the retained particle under a policy's :draw"
                      {:type ::draw-with-retained})))
    (itrace/policy
     (assoc opts :draw
            (fn [sp _]
              (let [address (:savepoint/address sp)]
                (when (contains? retained address)
                  (let [v (get retained address)
                        {:keys [dist options]} (:savepoint/payload sp)
                        proposal (:proposal options)]
                    {:value v
                     :log-proposal (if proposal
                                     (dist/logpdf proposal v)
                                     (dist/draw-logpdf dist v))}))))))))

(defn- rejuvenation-move
  "The j-th move resample-move makes on a trace, `(move t opts j)`:
  `mh-step` with `rejuvenate`'s `:propose`, or one iteration of its
  `:kernel` (a Markov kernel, `foerster.moves.kernel`) compiled for this
  particle, its iterations numbered apart by the kernel's stride."
  [rejuvenate]
  (if-let [kernel (:kernel rejuvenate)]
    (let [{:keys [step iteration-stride]} (transition/options kernel)]
      (fn [t opts j] (step t (assoc opts :iteration (* j iteration-stride)))))
    (fn [t opts j] (itrace/mh-step t (assoc opts :iteration j)))))

(defn- check-rejuvenation-kernel!
  "Refuse a `:rejuvenate` `:kernel` that is not a fixed Markov kernel able
  to share anchors with the particle's population, or that comes with a
  `:propose` of its own."
  [{:keys [kernel propose]} retained]
  (when kernel
    (when retained
      ;; the retained particle's state before a move is drawn backwards
      ;; through the move, which needs a reversible move; a cycle's reverse
      ;; is the cycle run backwards
      (throw (ex-info ":rejuvenate's :kernel is not supported with :retained (particle Gibbs): use :propose"
                      {:type ::invalid-rejuvenation})))
    (when-not (k/markov-kernel? kernel)
      (throw (ex-info ":rejuvenate's :kernel is a Markov kernel (foerster.moves.kernel)"
                      {:type ::invalid-rejuvenation :kernel kernel})))
    (when propose
      (throw (ex-info ":rejuvenate takes a :kernel or a :propose, not both: the kernel proposes"
                      {:type ::invalid-rejuvenation})))
    (let [prepared (transition/prepare kernel)]
      (when (transition/adaptation? prepared)
        (throw (ex-info "A rejuvenation kernel has fixed tuning: run warm-up (:burn) as a separate chain"
                        {:type ::invalid-rejuvenation})))
      (when-not (contains? (:retention (:capabilities prepared)) :shared-anchors?)
        (throw (ex-info "A rejuvenation kernel must share anchors with its population (a custom kernel declares :retains?)"
                        {:type ::invalid-rejuvenation}))))))

(defn- move-options
  "The options of a rejuvenation move of `t`, a trace standing at its k-th
  barrier: one latent site of the window selected uniformly, `rejuvenate`'s
  proposal (default the prior), `policy`'s options, and the trace's
  constrained values kept. Replays stop at the k-th barrier."
  [t k lag rejuvenate policy anchor?]
  (let [count-movable #(count (movable % k lag))]
    {:select (fn [t _]
               (let [ms (movable t k lag)]
                 (if (empty? ms)
                   {:targets #{} :log-selection (constantly 0.0)}
                   {:targets #{(random/pick-uniformly ms)}
                    :log-selection #(- (Math/log (double (count-movable %))))})))
     :propose (or (:propose rejuvenate) proposal/prior)
     :policy-options (itrace/policy-options policy)
     :constraints (constrained-values
                   (if lag
                     {:trace/entries (into {} (map (juxt :address identity))
                                           (window-entries t k lag))}
                     t))
     :until (until-barrier k)
     :anchor? anchor?}))

(defn- retained-stages
  "Conditional SMC with resample-move, made exact: the retained trajectory
  is the state AFTER each barrier's move, and its state before the move is
  drawn backwards through the move's reversal. The moves are reversible
  Metropolis-Hastings kernels, so the reversal is the move itself: from the
  last barrier back to the first, the path's prefix is run to barrier k and
  moved there exactly as every other particle moves.

  Resolves {k path}: the full path the retained particle follows into
  barrier k (its values up to k before the move there). After the move it
  continues on the next barrier's path, which agrees with the one it moved
  to, and after the last barrier on `retained` itself. Keeping the retained
  particle unmoved instead leaves the conditional target off (an exact
  enumeration of one sweep: 2·10⁻⁴ to 3·10⁻³ in total variation)."
  [model retained policy rejuvenate anchor? lag seed executor opts]
  (let [moves (:moves rejuvenate 1)
        move (rejuvenation-move rejuvenate)
        particle-policy (or policy (itrace/policy))
        ;; one run of `path` (to barrier k, or whole) in a session of its
        ;; own — a session runs one computation — closed as soon as `use`
        ;; has what it needs: (use trace ok fail)
        with-run (fn [path k use]
                   (fn [resolve reject]
                     (let [seed (sp/derive-seed seed ::retained (or k 0))
                           root (lt/world opts (when executor {:executor executor}))
                           session (lt/open-session! root true {:seed seed})
                           close (lt/close-session-op session root)
                           closing (fn [f] (fn [x] (close (fn [_] (f x)) (fn [_] (f x)))))
                           ok (closing resolve)
                           fail (closing reject)]
                       ((itrace/run session model (retained-policy path policy)
                                    (cond-> {:anchor? anchor?} k (assoc :until (until-barrier k))))
                        (fn [t]
                          (try (use t ok fail)
                               (catch #?(:clj Throwable :cljs :default) e (fail e))))
                        fail))))]
    (fn [resolve reject]
      ((with-run retained nil
         (fn [t ok fail]
           (if (:trace/error t)
             (fail (:trace/error t))
             (ok (or (spindel/get-in-world (:trace/world t) [:inference :barriers]) 0)))))
       (fn [barriers]
         (letfn [(stage [k path paths]
                   (if (zero? k)
                     (resolve paths)
                     ((with-run path k
                        (fn [t0 ok fail]
                          (letfn [(step [j t]
                                    (if (= j moves)
                                      (ok (merge path (itrace/choices t)))
                                      ((move t (move-options t k lag rejuvenate particle-policy anchor?) j)
                                       (fn [{t' :trace}] (step (inc j) t'))
                                       fail)))]
                            (if (:trace/pending t0)
                              (step 0 t0)
                              (fail (ex-info "The retained trajectory ends before a barrier it passed"
                                             {:type ::retained-path :barrier k}))))))
                      (fn [before] (stage (dec k) before (assoc paths k before)))
                      reject)))]
           (stage barriers retained {})))
       reject))))

(defn- stream-site?
  "A sample site whose value arrives from outside (`(sample d :stream true)`),
  see `stream`."
  [sp]
  (and (= itrace/choose-site (:savepoint/site sp))
       (:stream (:options (:savepoint/payload sp)))))

(defn- remember-source! [world]
  ;; The source includes the actual post-selection weight (also after MH).
  ;; Keeping a cursor avoids copying the trace or subtracting log zero later.
  (spindel/assoc-in-world! world [:inference ::source]
                           [(weight-of world)
                            (count (spindel/get-in-world world [:savepoint/trace :trace/order]))]))

(defn- smcp3-proposal! [{:keys [updates log-q reverse log-jacobian] :as proposed}]
  (when-not (and (map? updates)
                 (or (transform/finite-number? log-q)
                     (and (empty? updates) (not (contains? proposed :log-q)) (nil? reverse)))
                 (or (not (contains? proposed :log-jacobian)) (transform/finite-number? log-jacobian)))
    (throw (ex-info "SMCP3 needs an :updates map and finite proposal and Jacobian scores"
                    {:type ::invalid-proposal})))
  (transport/require-jacobian! proposed "An SMCP3 forward kernel"))

(defn- replay-policy [base t0 updates]
  (let [move (itrace/policy
              (assoc base
                     :keep? true
                     :constraints (merge (:constraints base) (constrained-values t0))
                     :draw (fn [s _]
                             (when-let [entry (find updates (:savepoint/address s))]
                               ;; The pair scores its own draws, once.
                               {:value (val entry) :symmetric? true}))))]
    (fn [s old]
      (if (stream-site? s)
        ;; A pushed datum is an observation on every subsequent replay.
        (if (:observed? (:note old))
          (move (update s :savepoint/payload assoc :observed? true :value (:value old)) old)
          (throw (ex-info "SMCP3 reached a stream site without a supplied observation"
                          {:type ::missing-observation :address (:savepoint/address s)})))
        (move s old)))))

(defn- check-updates! [t updates applied?]
  (doseq [[a v] updates]
    (let [e (get-in t [:trace/entries a])
          note (:note e)]
      (when (or (:observed? note) (:constrained? note))
        (throw (ex-info "An SMCP3 update changes an observed or constrained site"
                        {:type ::fixed-site :address a})))
      (when (dist/law-identity? (:dist note))
        (throw (ex-info "SMCP3 cannot change a site without a density"
                        {:type ::unscored-site :address a})))
      (when (and applied? (not (and (itrace/latent? e) (:moved? note) (= v (:value e)))))
        (throw (ex-info "SMCP3 replay did not apply a requested latent update"
                        {:type ::unapplied-update :address a}))))))

(defn- verified-proposal?
  "Whether `p` is a `foerster.proposal` whose density is right by
  construction (`proposal/verified?`)."
  [p]
  (and (proposal/proposal? p) (proposal/verified? p)))

(defn- fixing-policy?
  "Whether `policy` only fixes or intervenes on sites, or proposes with a
  verified proposal: made by `foerster.runtime.trace/policy` with no options
  but `:constraints`, `:interventions` and such a `:draw`."
  [policy]
  (when-let [options (itrace/policy-options policy)]
    (every? (fn [[k v]] (or (nil? v) (#{:constraints :interventions} k)
                            (and (= :draw k) (verified-proposal? v))))
            options)))

(defn evidence-status
  "The normalizer status (`foerster.contract`) of savepoint SMC run with
  `opts`. :unbiased for SMC whose proposals are the prior: every resampling
  scheme here gives particle i N·wᵢ offspring in expectation, resampling may
  be decided adaptively from the current weights (an αSMC, Whiteley, Lee &
  Heine 2016), and resample-move's MH moves leave each barrier's target
  invariant. A `:policy` that only fixes sites (`:constraints`, as PMMH's
  θ) or intervenes on them keeps that: the estimate is of the evidence of
  the constrained or intervened program. So does a built-in proposal
  (`:proposal`, `foerster.proposal/verified?`): the weights correct for it
  exactly. :unverified when a correction
  rests on the caller (a policy's proposals or other options, a policy
  function not made by `foerster.runtime.trace/policy`, SMCP3's kernels, a
  rejuvenation `:propose`, a rejuvenation `:kernel` with a user-written
  part), for conditional SMC (`:retained`), and for the
  variants not argued here (`:enumerate`, `:batch`, forked populations)."
  [{:keys [policy retained ancestor-sampling? enumerate smcp3 batch adopt rejuvenate]}]
  (if (or (and policy (not (fixing-policy? policy)))
          retained ancestor-sampling? enumerate smcp3 batch adopt
          (and (:propose rejuvenate) (not (verified-proposal? (:propose rejuvenate))))
          (and (:kernel rejuvenate)
               (not (:verified? (:capabilities (transition/prepare (:kernel rejuvenate)))))))
    :unverified
    :unbiased))

(declare run-particles*)

(defn- stream-entry? [entry] (boolean (:stream (:options (:payload entry)))))

(defn- retained-steps
  "The stream steps `:retain` keeps of each particle's trace: nil for all of
  them, k for the last k."
  [retain]
  (cond
    (or (nil? retain) (= :all retain)) nil
    (= :filtering retain) 1
    (and (map? retain) (pos-int? (:last retain))) (:last retain)
    :else (throw (ex-info ":retain is :all, :filtering or {:last k}, k > 0"
                          {:type ::invalid-retain :retain retain}))))

(defn- windowed
  "`trace` without the sites before its last `k` stream steps. A step ends at
  a stream site, so what is kept starts right after the (k+1)-th most recent
  one: with k = 1, the step whose observation was just scored (the latent
  state it observed, the observation, what followed) and the sites the
  particle drew since, up to the stream site it waits at. A call drops the
  step that just aged out, so it costs the window, not the history."
  [k trace]
  (let [order (:trace/order trace)
        entries (:trace/entries trace)
        cut (loop [i (dec (count order)) seen 0]
              (cond
                (neg? i) 0
                (stream-entry? (get entries (nth order i)))
                (if (= (inc k) (inc seen)) (inc i) (recur (dec i) (inc seen)))
                :else (recur (dec i) seen)))]
    (if (zero? cut)
      trace
      ;; a fresh vector, not a subvec: a subvec would hold the history
      (assoc trace
             :trace/order (into [] (drop cut) order)
             :trace/entries (persistent! (reduce dissoc! (transient entries) (subvec order 0 cut)))))))

(defn- run-particles
  "`run-particles*` with the `:proposal` option made the policy's `:draw`
  (`foerster.runtime.trace/with-proposal`)."
  [model n opts callbacks]
  (run-particles* model n (itrace/with-proposal opts) callbacks))

(defn- run-particles*
  "The particle machinery shared by `smc` and `stream`. Starts `model` with
  `n` particles and returns `{:supply! (fn [value])}`.

  Particles run until each is parked or has returned. Parked at an observe:
  when all are, the population is resampled (see `smc`) and resumed. Parked
  at a stream site: when all particles are parked there or have returned,
  `on-idle` gets the current measure; `supply!` then scores every stream site
  with the value, which turns them into an ordinary barrier. When all have
  returned, `on-done` gets the final measure; `on-error` any failure."
  [model n {:keys [resample-threshold policy executor retained ancestor-sampling? root copy? enumerate
                   anchors rejuvenate resampling genealogy? smcp3 adopt batch retain] :as opts}
   {:keys [on-idle on-done on-error]}]
  (when-not (pos-int? n)
    (throw (ex-info "SMC needs at least one particle" {:type ::invalid-particles :particles n})))
  (when (and batch (or retained anchors smcp3 (not (pos-int? batch))))
    (throw (ex-info ":batch is a positive count, not combined with :retained, :anchors or :smcp3"
                    {:type ::invalid-batch :batch batch})))
  (when (and adopt anchors)
    ;; siblings would share anchors, which each one's reachability GC could
    ;; abandon under the other
    (throw (ex-info "A population with anchors cannot be forked"
                    {:type ::fork-with-anchors})))
  (when (and copy? anchors)
    (throw (ex-info "Anchors in copied (canonical) worlds are not supported yet"
                    {:type ::anchors-in-copies})))
  (when (and rejuvenate policy (not (contains? (meta policy) :org.replikativ.foerster.runtime.trace/options)))
    (throw (ex-info ":rejuvenate repeats the particles' policy in its moves: pass one made by foerster.runtime.trace/policy"
                    {:type ::opaque-policy})))
  (when (and rejuvenate retained on-idle)
    ;; the retained trajectory is drawn backwards through every barrier's
    ;; move before the sweep: it needs the values of stream sites not yet seen
    (throw (ex-info ":rejuvenate with :retained needs the whole trajectory: not with smc/stream"
                    {:type ::rejuvenate-retained-stream})))
  (when (and ancestor-sampling? policy
             (not (contains? (meta policy) :org.replikativ.foerster.runtime.trace/options)))
    ;; ancestor sampling re-scores futures under the policy's options: an
    ;; opaque policy would silently score them without its temperature and
    ;; interventions
    (throw (ex-info ":ancestor-sampling? re-scores under the particles' policy: pass one made by foerster.runtime.trace/policy"
                    {:type ::opaque-policy})))
  (when (and rejuvenate retained ancestor-sampling?)
    ;; PGAS redraws the retained particle's past from the particles' pre-move
    ;; states; its exact construction with moves is not implemented
    ;; target: an exact enumeration puts the stationary law off by TV ~ 1e-3
    (throw (ex-info ":rejuvenate is not supported with :ancestor-sampling?"
                    {:type ::rejuvenate-with-ancestor-sampling})))
  (when (and smcp3 (not anchors))
    (throw (ex-info ":smcp3 needs :anchors to replay from"
                    {:type ::smcp3-without-anchors})))
  (when smcp3
    (pair/check! smcp3 ":smcp3")
    (when (and policy (not (itrace/original-policy? policy)))
      (throw (ex-info ":smcp3 needs a policy made by foerster.runtime.trace/policy"
                      {:type ::opaque-policy}))))
  (when (and smcp3 retained)
    (throw (ex-info ":smcp3 is not supported in conditional SMC (:retained)"
                    {:type ::smcp3-with-retained})))
  (when (and rejuvenate (not anchors))
    (throw (ex-info ":rejuvenate needs :anchors to replay from"
                    {:type ::rejuvenate-without-anchors})))
  (check-rejuvenation-kernel! rejuvenate retained)
  (when-let [other (and enumerate (some #(when (get opts %) %) [:retained :anchors :rejuvenate :smcp3 :copy? :batch]))]
    (throw (ex-info (str ":enumerate is not supported with " other)
                    {:type ::enumerate-with-unsupported :option other})))
  (when-let [other (and (retained-steps retain)
                        (some #(when (get opts %) %) [:retained :anchors :rejuvenate :smcp3]))]
    ;; they replay or condition on the whole trajectory
    (throw (ex-info (str ":retain is not supported with " other)
                    {:type ::retain-with-unsupported :option other})))
  (let [threshold (or resample-threshold 0.5)
        evidence-contract (contract/weighted-population {:normalizer (evidence-status opts)})
        window (retained-steps retain)
        anchor? (anchor-predicate anchors)
        lag (:lag anchors)
        ;; {anchor-id anchor}: every anchor that may still be pending
        registry (atom {})
        handler-table (volatile! nil)
        ;; the retained particle's policy; with moves it changes at every
        ;; barrier to the path of the next stage (`retained-stages`)
        retained-now (atom (when retained (retained-policy retained policy)))
        stages (atom nil)
        policy-of (if retained
                    (let [policy (or policy (itrace/policy))]
                      (fn [slot] (if (= 0 slot) @retained-now policy)))
                    (constantly (or policy (itrace/policy))))
        ;; one draw from the process generator per run: the session's seed
        ;; keys every world's streams and every barrier's draws, so runs in
        ;; parallel (IPMCMC's nodes) do not depend on how they interleave
        seed (or (:seed adopt) (:seed opts) (random/fresh-seed))
        barriers (atom (or (:barriers adopt) 0))
        ;; controllers sharing the session (forks of a population): the
        ;; last one to finish closes it
        leases (or (:leases adopt) (atom 1))
        forks (atom 0)
        ;; the session reads `:seed` and `:handlers`; the run's options may
        ;; carry its own `:seed`
        owned-root? (if adopt (:owned-root? adopt) (nil? root))
        session-opts (select-keys (merge {:seed seed} opts) [:handlers :seed])
        allocate-session #(lt/open-session! (or root (lt/world opts (when executor {:executor executor})))
                                            owned-root? session-opts)
        close-session #(lt/close-session-op % (when owned-root? (sp/root %)))
        session (or (:session adopt)
                    (if-let [resources (:inference-scope opts)]
                      (scope/acquire! resources allocate-session close-session)
                      (allocate-session)))
        root (sp/root session)
        forkable? (not (or anchors retained copy?))
        ;; Sibling stream controllers share the session. Each also joins the
        ;; worlds it admitted, including particles running between barriers.
        particles (when (and on-idle forkable?) (lt/create #(sp/release-world! session %)))
        particle-opts (when particles (lt/with {} particles))
        fork-particle! (if particles
                         (fn [site & [fork-opts]]
                           (lt/with-admission
                             particle-opts
                             #(let [child (sp/fork! site fork-opts)]
                                (lt/own! particle-opts (:savepoint/world child))
                                child)))
                         sp/fork!)
        ;; {:parked {slot {:sp sp :value v}}  at an observe (or a supplied stream
        ;;                                    site), resumed with v after the barrier
        ;;  :streaming {slot sp}               at a stream site, waiting for a value
        ;;  :done {slot {:sample s :log-weight w}}
        ;;  :log-z accumulated :in-barrier? :finished?}
        state (atom {:parked {} :streaming {} :done {} :log-z 0.0
                     :rejuvenation {:moves 0 :accepted 0}
                     :history []})
        close-waiters (atom [])
        closed! (fn []
                  (when particles (lt/finish! particles))
                  (doseq [then (first (reset-vals! close-waiters nil))]
                    (pcps/invoke-continuation then)))
        ;; The last controller closes the shared session and gives back its
        ;; owned root. Concurrent closes of this controller join the same work.
        close! (fn close!
                 ([] (close! (fn [])))
                 ([then]
                  (let [[before _] (swap-vals! close-waiters #(when % (conj % then)))]
                    (cond
                      (nil? before) (then)
                      (empty? before)
                      (if (zero? (swap! leases dec))
                        ((close-session session)
                         (fn [_] (closed!))
                         (fn [e] (log/warn :smc/close-failed {:error e}) (closed!)))
                        ;; Keep the shared session open for the other controllers.
                        (if particles
                          (do (lt/cancel! particles)
                              ((lt/finish-op particles)
                               (fn [_] (closed!))
                               (fn [e] (log/warn :smc/close-failed {:error e}) (closed!))))
                          (closed!)))))))
        ;; the outcome is delivered after the session closed, so a caller
        ;; that stops its executor on it stops no cleanup half-way — unless
        ;; the session lives in the caller's scope, which quiesces only when
        ;; the caller ends it, after the outcome
        finish! (fn [callback outcome]
                  (let [deliver! #(if (:scope opts)
                                    (do (callback outcome) (close!))
                                    (close! (fn [] (callback outcome))))
                        [before _] (swap-vals! state
                                               (fn [s]
                                                 (if (:finished? s)
                                                   s
                                                   (cond-> (assoc s :finished? true)
                                                     (:launching? s) (assoc :deliver! deliver!)))))]
                    (when-not (or (:finished? before) (:launching? before))
                      (deliver!))))
        fail! #(finish! on-error %)
        ;; without `on-idle` the caller takes no stream: waiting at a
        ;; stream site is a failure, and the session closes with it
        idle! (fn [m]
                (if on-idle
                  (on-idle m)
                  (fail! (ex-info "The model has stream sites; run it with smc/stream"
                                  {:type ::stream-sites}))))
        measure (fn [{:keys [parked streaming done log-z rejuvenation history]}]
                  (cond-> (assoc (m/empirical
                                  (mapv (fn [slot]
                                          (if-let [d (get done slot)]
                                            [(:sample d) (:log-weight d)]
                                            (let [w (:savepoint/world (or (:sp (get parked slot))
                                                                          (get streaming slot)))]
                                              [(sample-of w nil true) (weight-of w)])))
                                        (range n)))
                                 :log-normalizer log-z
                                 :inference-contract evidence-contract)
                    true (assoc :history history)
                    rejuvenate (assoc :rejuvenation rejuvenation)))]
    (letfn [(arrived! []
              ;; the last arrival claims the barrier, atomically: two particles
              ;; may arrive on two executor threads at once
              (let [[before after]
                    (swap-vals! state
                                (fn [{:keys [parked streaming done in-barrier?] :as st}]
                                  (if (and (not in-barrier?)
                                           (= n (+ (count parked) (count streaming) (count done))))
                                    (assoc st :in-barrier? true)
                                    st)))]
                (when (and (:in-barrier? after) (not (:in-barrier? before)))
                  (let [{:keys [parked streaming]} after]
                    (cond
                      (seq parked) (barrier!)
                      ;; the population stays claimed until `supply!` hands
                      ;; it a value: a particle whose `arrived!` runs late
                      ;; must not declare it idle a second time
                      (seq streaming) (do (swap! state assoc :idle? true)
                                          (when window (forget! streaming))
                                          (idle! (measure (if window @state after))))
                      :else (finish! on-done (measure after)))))))

            (forget! [streaming]
              ;; `:retain`: each waiting particle keeps the sites of its last
              ;; `window` steps, and the measure the last `window` barriers
              (doseq [sp (vals streaming)]
                (spindel/update-in-world! (:savepoint/world sp) [:savepoint/trace] #(windowed window %)))
              (swap! state update :history
                     (fn [h] (if (> (count h) window) (into [] (drop (- (count h) window)) h) h))))

            (run-site! [sp]
              (try
                (let [slot (slot-of (:savepoint/world sp))]
                  (cond
                    (and batch (stream-site? sp))
                    (fail! (ex-info ":batch does not apply to stream sites" {:type ::batch-with-stream}))

                    (stream-site? sp)
                    (do (swap! state assoc-in [:streaming slot] sp)
                        (arrived!))

                    (and enumerate (derive/enumerated enumerate sp)
                         (derive/enumerable? sp (policy-of slot)))
                    ((derive/enumerate-site sp (derive/enumerated enumerate sp) (policy-of slot) session fork-particle!)
                     (fn [policy] (decide-site! sp slot nil policy))
                     fail!)

                    ;; the savepoint is its own anchor: resumed, it stays
                    ;; forkable until disposed (as `spindel.trace` records)
                    (and anchor? (anchor? sp))
                    (do (swap! registry assoc (trace/anchor-id sp) sp)
                        (decide-site! sp slot sp))

                    :else (decide-site! sp slot nil)))
                (catch #?(:clj Throwable :cljs :default) e (fail! e))))

            (decide-site! [sp slot anchor & [policy]]
              (try
                (let [{:keys [value]} (decide! (or policy (policy-of slot)) sp anchor)]
                  (cond
                    (not (itrace/barrier-site? sp)) (sp/resume! sp value)
                    batch (join-batch! sp slot value)
                    :else (do (swap! state assoc-in [:parked slot] {:sp sp :value value})
                              (arrived!))))
                (catch #?(:clj Throwable :cljs :default) e (fail! e))))

            ;; -----------------------------------------------------------------
            ;; Arrival-batched resampling (`:batch B`): a particle at its k-th
            ;; barrier joins stage k's open batch; a full batch — or the last
            ;; one, once no other particle can still reach stage k — resamples
            ;; within itself, every child weighted by the batch's mean weight.
            ;; Weights are never reset, so the evidence is the final mean
            ;; weight. Each batch's resampling preserves its total weight in
            ;; expectation whatever decided its membership, so the estimate
            ;; stays unbiased with arrival order depending on the state.
            ;; -----------------------------------------------------------------
            (stage-of [world] (or (spindel/get-in-world world [:inference :barriers]) 0))

            (join-batch! [sp slot value]
              (let [k (stage-of (:savepoint/world sp))]
                (claim-batch! k #(-> %
                                     (update-in [:stages k :batch] (fnil conj []) {:slot slot :sp sp :value value})
                                     (update-in [:stages k :arrived] (fnil inc 0))))))

            (close-batch! [k] (claim-batch! k identity))

            (claim-batch! [k change]
              ;; one atomic step: `change` (joining), then claiming the stage's
              ;; open batch when it is full, or when every particle has arrived
              ;; at k or finished before it
              (let [[before after]
                    (swap-vals! state
                                (fn [st]
                                  (let [st (change st)
                                        {open :batch arrived :arrived} (get-in st [:stages k])
                                        finished-before (count (filter #(< (:stage %) k) (vals (:done st))))
                                        last? (= n (+ (or arrived 0) finished-before))]
                                    (if (and (seq open) (or (>= (count open) batch) last?))
                                      (-> st
                                          (assoc-in [:stages k :claimed] open)
                                          (assoc-in [:stages k :batch] [])
                                          (update-in [:stages k :batches] (fnil inc 0)))
                                      (assoc-in st [:stages k :claimed] nil)))))
                    taken (get-in after [:stages k :claimed])]
                (when taken
                  (resample-batch! k (get-in before [:stages k :batches] 0) taken))))

            (resample-batch! [k index entries]
              (let [log-ws (mapv #(weight-of (:savepoint/world (:sp %))) entries)
                    ;; a batch folds nothing into a normalizer: its children
                    ;; carry the batch's mean weight on
                    {weights :selection ess :ess mean :log-mean} (weights/barrier log-ws 0.0)
                    size (count entries)
                    resample? (< ess (* threshold size))]
                (swap! state update :history conj {:stage k :batch index :size size
                                                   :ess ess :resampled? resample?})
                (if-not resample?
                  (resume-all! (map (juxt :sp :value) entries) fail!)
                  (let [ancestors (random/with-stream* seed [::batch k index]
                                    #(weights/resample resampling weights size))
                        sources (mapv #(:sp (nth entries %)) ancestors)]
                    ((if copy? (all-copied sources) (all-forked fork-particle! sources))
                     (fn [children]
                       (doseq [[{:keys [slot]} child] (map vector entries children)
                               :let [w (:savepoint/world child)]]
                         (spindel/update-in-world! w [:inference :slot] (constantly slot))
                         (spindel/update-in-world! w [:inference :log-weight] (constantly mean)))
                       (doseq [{:keys [sp]} entries :when (sp/pending? sp)]
                         (sp/abandon! sp))
                       (resume-all! (map (fn [child a] [child (:value (nth entries a))]) children ancestors) fail!))
                     fail!)))))

            (batch-finished! [stage]
              ;; a particle that finished before later stages may close their
              ;; last batches; when every particle has finished, inference is
              ;; done
              (let [st @state]
                (doseq [k (keys (:stages st)) :when (> k stage)]
                  (close-batch! k))
                (when (= n (count (:done @state)))
                  (finish! on-done (measure @state)))))

            (spawn! [first-sp]
              ;; A particle can fail during activation. Finish claims the
              ;; outcome then, but closing the session must wait until the
              ;; launch is done borrowing the other children: the launcher
              ;; and each particle's activation hold the launch, and the
              ;; last to let go delivers an outcome claimed meanwhile.
              (let [[before _] (swap-vals! state #(if (:finished? %) % (assoc % :launching? true)))]
                (when-not (:finished? before)
                  (let [holds (atom 1)
                        let-go! (fn []
                                  (when (zero? (swap! holds dec))
                                    (let [[before _] (swap-vals! state dissoc :launching? :deliver!)]
                                      (when-let [deliver! (:deliver! before)] (deliver!)))))
                        activate! (fn [slot child]
                                    (try
                                      (when-not (:finished? @state)
                                        (lt/with-admission
                                          opts
                                          (fn []
                                            (lt/check! opts)
                                            (spindel/update-in-world! (:savepoint/world child) [:inference :slot] (constantly slot))
                                            (if (= start-site (:savepoint/site child))
                                              (sp/resume! child nil)
                                              (run-site! child)))))
                                      (catch #?(:clj Throwable :cljs :default) e (fail! e))
                                      (finally (let-go!))))]
                    (try
                      (lt/with-admission
                        opts
                        (fn []
                          (let [sources (vec (repeat n first-sp))]
                            ((if copy? (all-copied sources) (all-forked fork-particle! sources))
                             (fn [children]
                               (when-not copy? (sp/abandon! first-sp))
                               ;; the particles start together, as after a
                               ;; barrier (`resume-all!`): a particle's first
                               ;; site may draw a slow law in its handler
                               (swap! holds + (count children))
                               (execution/spread! nil (count children)
                                                  #(activate! % (nth children %))))
                             fail!))))
                      (catch #?(:clj Throwable :cljs :default) e (fail! e))
                      (finally (let-go!)))))))

            (barrier! []
              (let [k (swap! barriers inc)
                    go! #(random/with-stream* seed [::barrier k] (fn [] (barrier-at! k)))]
                (if smcp3 (smcp3-all! go!) (go!))))

            (resume-parked! [parked]
              (when smcp3
                (doseq [{:keys [sp]} (vals parked)]
                  (remember-source! (:savepoint/world sp))))
              (resume-all! (map (fn [[_ {:keys [sp value]}]] [sp value]) (sort-by key parked)) fail!))

            (smcp3-all! [continue!]
              ;; every parked particle takes its SMCP3 step, then the barrier
              ;; resamples on the updated weights
              (let [parked (:parked @state)
                    slots (vec (keys parked))
                    results (atom parked)
                    remaining (atom (count slots))]
                (if (empty? slots)
                  (continue!)
                  (doseq [slot slots]
                    (let [entry (get parked slot)
                          world (:savepoint/world (:sp entry))
                          [incoming cursor] (or (spindel/get-in-world world [:inference ::source]) [0.0 0])
                          complete (fn [result]
                                     (swap! results assoc slot result)
                                     (when (zero? (swap! remaining dec))
                                       (swap! state assoc :parked @results)
                                       (continue!)))]
                      (if (= incoming ##-Inf)
                        (complete entry)
                        (smcp3-particle! slot entry incoming cursor complete)))))))

            (smcp3-particle! [slot {:keys [sp value] :as entry} incoming cursor done]
              (try
                (let [world0 (:savepoint/world sp)
                      k (spindel/get-in-world world0 [:inference :barriers])
                      w0 (weight-of world0)
                      t0 (assoc (particle-trace session world0) :trace/pending sp :trace/pending-value value)
                      {:keys [updates log-q reverse log-jacobian]}
                      (smcp3-proposal!
                       (random/in-world-stream world0 [::smcp3 k]
                                               #((:forward smcp3) (itrace/choices t0) t0)))]
                  (if (empty? updates)
                    ;; staying is a move too: its densities still weigh
                    (do (spindel/update-in-world! world0 [:inference :log-weight]
                                                  (constantly (+ w0 (transport/correction 0.0 (or log-q 0.0)
                                                                                          ((:backward smcp3) (itrace/choices t0) reverse)
                                                                                          log-jacobian))))
                        (done entry))
                    (let [from (trace/earliest t0 (keys updates))
                          _ (check-updates! t0 updates false)
                          _ (when-not (get-in t0 [:trace/entries from :savepoint])
                              (throw (ex-info "An SMCP3 update changes a site without an anchor"
                                              {:type ::no-anchor :address from})))
                          base (itrace/policy-options (policy-of slot))
                          move (replay-policy base t0 updates)]
                      ((itrace/replay-sound t0 from move {:anchor? anchor?
                                                          :until (until-barrier k)
                                                          :seed (sp/derive-seed (sp/seed world0) ::smcp3 k)})
                       (fn [t1]
                         (try
                           (when-let [error (:trace/error t1)] (throw error))
                           (if-not (:trace/pending t1)
                             ;; K proposed a state the program cannot reach:
                             ;; the particle stays, with no weight
                             (do (trace/release! t1 t0)
                                 (spindel/update-in-world! world0 [:inference :log-weight] (constantly ##-Inf))
                                 (done entry))
                             (let [_ (check-updates! t1 updates true)
                                   increment (transport/correction (itrace/bridge-log-ratio t0 t1 from cursor)
                                                                   log-q ((:backward smcp3) (itrace/choices t1) reverse)
                                                                   log-jacobian)
                                   w1 (:trace/world t1)]
                               (spindel/update-in-world! w1 [:inference :slot] (constantly slot))
                               (spindel/update-in-world! w1 [:inference :log-weight] (constantly (+ incoming increment)))
                               (sp/install-handlers! w1 @handler-table)
                               (swap! registry merge (anchors-of t1 k lag))
                               ;; the particle continues in t1's world
                               (when (sp/pending? sp) (sp/abandon! sp))
                               (sp/release-world! session world0)
                               (done {:sp (:trace/pending t1) :value (:trace/pending-value t1)})))
                           (catch #?(:clj Throwable :cljs :default) e (fail! e))))
                       fail!))))
                (catch #?(:clj Throwable :cljs :default) e (fail! e))))

            (barrier-at! [k]
              (if (and retained ancestor-sampling? (contains? (:parked @state) 0))
                ;; PGAS: the retained particle redraws the past it continues
                ;; from, ∝ w_i · p(retained future | particle i's past)
                (let [parked (:parked @state)
                      candidates (vec (sort (keys parked)))]
                  ((score-futures (mapv #(get parked %) candidates))
                   (fn [scores]
                     (let [combined (mapv (fn [slot score]
                                            (+ (weight-of (:savepoint/world (:sp (get parked slot)))) score))
                                          candidates scores)]
                       (resample-with! k (nth candidates
                                              (random/with-stream* seed [::ancestor k]
                                                #(weights/sample-categorical (weights/normalize-log-weights combined)))))))
                   fail!))
                (resample-with! k 0)))

            (score-futures [entries]
              ;; each parked particle's future replayed on the retained values
              ;; in a fork under a handler table of its own; its final weight
              ;; (from 0) is log p(retained latents, observations | its past)
              ;; under the target every particle is weighted by: the caller's
              ;; policy (its temperature, interventions, constraints) with the
              ;; retained values as constraints
              (fn [resolve reject]
                (let [k (count entries)
                      scores (object-array k)
                      remaining (atom k)
                      failed? (atom false)
                      scoring (itrace/policy
                               (update (dissoc (itrace/policy-options policy) :draw)
                                       :constraints merge retained))
                      done! (fn [i score]
                              (aset scores i score)
                              (when (zero? (swap! remaining dec))
                                (resolve (vec scores))))]
                  (dotimes [i k]
                    (let [{:keys [sp value]} (nth entries i)]
                      ((async/now sp/fork! sp {:handlers
                                               {sp/any-site (fn [s] (sp/resume! s (:value (decide! scoring s))))
                                                sp/result-site (fn [{w :savepoint/world}]
                                                                 (let [score (weight-of w)]
                                                                   (sp/release-world! session w)
                                                                   (done! i score)))
                                                sp/error-site (fn [{w :savepoint/world}]
                                                                (sp/release-world! session w)
                                                                (done! i ##-Inf))
                                     ;; given back by its owner: the inference stops
                                                sp/abandoned-site (fn [e] (when (lt/released-end? e)
                                                                            (when (compare-and-set! failed? false true)
                                                                              (reject (:savepoint/payload e)))))}})
                       (fn [child]
                         (spindel/update-in-world! (:savepoint/world child) [:inference :log-weight] (constantly 0.0))
                         (sp/resume! child value))
                       (fn [e] (when (compare-and-set! failed? false true) (reject e)))))))))

            (resample-with! [k retained-ancestor]
              (let [{:keys [parked streaming done log-z]} @state
                    slots (vec (range n))
                    world-of (fn [slot] (:savepoint/world (or (:sp (get parked slot))
                                                              (get streaming slot))))
                    log-ws (mapv #(if-let [d (get done %)] (:log-weight d) (weight-of (world-of %)))
                                 slots)
                    ;; the barrier's ledger (`weights/barrier`); resampling a
                    ;; population that is all impossible (as conditional SMC
                    ;; always resamples) leaves it impossible
                    {weights :selection :keys [ess log-mean log-mass] reset-weight :reset}
                    (weights/barrier log-ws log-z)
                    resample? (or (some? retained)
                                  (< ess (* threshold n)))]
                (swap! state update :history conj
                       {:ess ess :resampled? resample?
                        ;; the barrier's factor of the evidence estimate
                        :log-mean-weight (when resample? log-mean)})
                (if-not resample?
                  (do (when lag (gc! parked streaming))
                      (swap! state assoc :parked {} :in-barrier? false)
                      (resume-parked! parked))
                  (let [ancestors (random/with-stream*
                                    seed [::resample k]
                                    #(if retained
                                      ;; conditional: slot 0 continues from its
                                      ;; own lineage, or the past PGAS drew for it
                                       (into [retained-ancestor]
                                             (weights/multinomial-resample weights (dec n)))
                                       (weights/resample resampling weights n)))
                        live? #(or (contains? parked %) (contains? streaming %))
                        ;; An ancestor with one child goes on as that child, in
                        ;; its own world. Only where nobody can return to the
                        ;; ancestor: not under anchors, whose ownership is
                        ;; counted per lineage, not in conditional SMC, nor
                        ;; where every child is to be a copy. A method that
                        ;; returns to a barrier must keep its savepoints and
                        ;; be excluded here.
                        offspring (frequencies ancestors)
                        goes-on? #(and (contains? parked %) (= 1 (offspring %))
                                       (not (or copy? anchor? retained)))
                        {kept-slots true forked-slots false}
                        (group-by #(boolean (goes-on? (nth ancestors %)))
                                  (filterv #(live? (nth ancestors %)) slots))
                        source (fn [a] (or (:sp (get parked a)) (get streaming a)))]
                    ;; the children restart at equal weight: the population's
                    ;; mass becomes the normalizer
                    (swap! state assoc :log-z log-mass)
                    (when genealogy?
                      (swap! state update :history
                             (fn [h] (update h (dec (count h)) assoc :ancestors ancestors))))
                    ((if copy?
                       (all-copied (mapv #(source (nth ancestors %)) forked-slots))
                       (all-forked fork-particle! (mapv #(source (nth ancestors %)) forked-slots)))
                     (fn [children]
                       (let [carried (into {} (keep (fn [slot]
                                                      (when-let [d (get done (nth ancestors slot))]
                                                        [slot (assoc d :log-weight reset-weight)])))
                                           slots)
                             placed (map (fn [slot child]
                                           (let [a (nth ancestors slot)
                                                 w (:savepoint/world child)]
                                             (spindel/update-in-world! w [:inference :slot] (constantly slot))
                                             (spindel/update-in-world! w [:inference :log-weight] (constantly reset-weight))
                                             ;; An idle stream can be resampled alongside an
                                             ;; observation. Its provisional weight was folded
                                             ;; into the normalizer at this resampling too.
                                             (when (and smcp3 (contains? streaming a))
                                               (remember-source! w))
                                             [slot child (get parked a)]))
                                         (concat forked-slots kept-slots)
                                         (concat children (map #(source (nth ancestors %)) kept-slots)))
                             parked' (into {} (keep (fn [[slot child p]]
                                                      (when p [slot {:sp child :value (:value p)}])))
                                           placed)
                             streaming' (into {} (keep (fn [[slot child p]] (when-not p [slot child])))
                                              placed)]
                         ;; a copied source continues in its copies, and one
                         ;; with a single child as that child; the others end
                         (doseq [sp (concat (keep (fn [[a {:keys [sp]}]] (when-not (goes-on? a) sp)) parked)
                                            (vals streaming))]
                           (when (sp/pending? sp) (sp/abandon! sp))
                           ;; the worlds go back at once; anchors in them keep
                           ;; only their basis
                           (sp/release-world! session (:savepoint/world sp)))
                         (let [continue!
                               (fn [parked']
                                 (when anchor? (gc! parked' streaming'))
                                 (swap! state assoc :parked {} :streaming streaming' :done carried
                                        :in-barrier? false)
                                 (if (empty? parked')
                                   (arrived!)
                                   (resume-parked! parked')))]
                           (if (and rejuvenate (seq parked'))
                             (rejuvenate! parked' continue!)
                             (continue! parked')))))
                     fail!)))))

            (gc! [parked streaming]
              ;; anchors no live particle's window reaches are given back
              (let [live (reduce (fn [acc sp]
                                   (let [w (:savepoint/world sp)]
                                     (merge acc (anchors-of (particle-trace session w)
                                                            (or (spindel/get-in-world w [:inference :barriers]) 0)
                                                            lag))))
                                 {}
                                 (concat (map :sp (vals parked)) (vals streaming)))]
                ;; an anchor is a resumed latent savepoint: disposing it
                ;; frees its basis
                (doseq [[id a] @registry
                        :when (not (contains? live id))]
                  (sp/dispose! a))
                (reset! registry live)
                (swap! state update-in [:rejuvenation :max-anchors] (fnil max 0) (count live))))

            (rejuvenate! [parked done!]
              ;; every resampled particle moves; the retained one takes the
              ;; state its path has after this barrier's move
              (let [slots (vec (keys parked))
                    results (atom parked)
                    remaining (atom (count slots))]
                (if (empty? slots)
                  (done! parked)
                  (doseq [slot slots]
                    ((if (and retained (= 0 slot)) move-retained! move-particle!)
                     slot (get parked slot)
                     (fn [entry]
                       (swap! results assoc slot entry)
                       (when (zero? (swap! remaining dec))
                         (done! @results))))))))

            (move-retained! [slot {:keys [sp value] :as entry} done]
              (try
                (let [world0 (:savepoint/world sp)
                      k (spindel/get-in-world world0 [:inference :barriers])
                      ;; the path after this barrier's move: the next stage's,
                      ;; or after the last barrier the retained trajectory
                      after (get @stages (inc k) retained)
                      w0 (weight-of world0)
                      t0 (assoc (particle-trace session world0) :trace/pending sp :trace/pending-value value)
                      changed (filterv #(not= (get after %) (get-in t0 [:trace/entries % :value]))
                                       (itrace/latent-addresses t0))]
                  (reset! retained-now (retained-policy after policy))
                  (if (empty? changed)
                    (done entry)
                    ((itrace/replay-sound t0 (trace/earliest t0 changed) @retained-now
                                          {:anchor? anchor?
                                           :until (until-barrier k)
                                           :seed (sp/derive-seed (sp/seed world0) ::retained k)})
                     (fn [t1]
                       (try
                         (if (or (:trace/error t1) (not (:trace/pending t1)))
                           (fail! (ex-info "The retained trajectory cannot be replayed to its moved state"
                                           {:type ::retained-path :barrier k}))
                           (let [w1 (:trace/world t1)]
                             (spindel/update-in-world! w1 [:inference :slot] (constantly slot))
                             (spindel/update-in-world! w1 [:inference :log-weight] (constantly w0))
                             (sp/install-handlers! w1 @handler-table)
                             (swap! registry merge (anchors-of t1 k lag))
                             (when (sp/pending? sp) (sp/abandon! sp))
                             (sp/release-world! session world0)
                             (done {:sp (:trace/pending t1) :value (:trace/pending-value t1)})))
                         (catch #?(:clj Throwable :cljs :default) e (fail! e))))
                     fail!)))
                (catch #?(:clj Throwable :cljs :default) e (fail! e))))

            (move-particle! [slot {:keys [sp value]} done]
              (try
                (let [world0 (:savepoint/world sp)
                      k (spindel/get-in-world world0 [:inference :barriers])
                      w0 (weight-of world0)
                      t0 (assoc (particle-trace session world0) :trace/pending sp :trace/pending-value value)
                      ;; stops at this particle's own k-th barrier
                      opts (assoc (move-options t0 k lag rejuvenate (policy-of slot) anchor?)
                                  :shared-anchors? true)
                      steps (:moves rejuvenate 1)
                      move (rejuvenation-move rejuvenate)
                      finish (fn [t]
                               (if (identical? (:trace/world t) world0)
                                 (done {:sp sp :value value})
                                 (let [w (:trace/world t)]
                                   ;; the moved particle continues in the
                                   ;; replay's world: it is the slot's now, with
                                   ;; the slot's weight
                                   (spindel/update-in-world! w [:inference :slot] (constantly slot))
                                   (spindel/update-in-world! w [:inference :log-weight] (constantly w0))
                                   ;; and does not keep the displaced world
                                   ;; alive as the source of reused tasks
                                   (sp/install-handlers! w @handler-table)
                                   (when (sp/pending? sp) (sp/abandon! sp))
                                   (sp/release-world! session world0)
                                   (done {:sp (:trace/pending t) :value (:trace/pending-value t)}))))]
                  (letfn [(step [j t]
                            (if (= j steps)
                              (finish t)
                              ((move t opts j)
                               (fn [{t' :trace accepted? :accepted?}]
                                 (swap! state update :rejuvenation
                                        #(-> % (update :moves inc)
                                             (update :accepted + (if accepted? 1 0))))
                                 (when accepted?
                                   (swap! registry merge (anchors-of t' k lag)))
                                 (step (inc j) t'))
                               fail!)))]
                    (step 0 t0)))
                (catch #?(:clj Throwable :cljs :default) e (fail! e))))

            (supply! [value]
              ;; every particle waiting at a stream site scores `value` there;
              ;; that is an ordinary barrier from here on
              (try
                (let [;; the idle population is claimed once: a stale step's
                      ;; push, or two at once, must not reopen a barrier
                      [before _] (swap-vals! state #(if (:idle? %) (assoc % :idle? false) %))
                      _ (when-not (:idle? before)
                          (throw (ex-info "The population is not waiting for a value"
                                          {:type ::not-waiting})))
                      {:keys [streaming]} before
                      ;; the pushed value is data: the site is decided as an
                      ;; observation of it, under the particle's own policy
                      ;; (tempered as an observe is, an intervention taking
                      ;; precedence), and the particle continues with the
                      ;; value decided
                      parked (into {} (map (fn [[slot sp]]
                                             (let [as-data (update sp :savepoint/payload assoc :observed? true :value value)
                                                   {decided :value} (decide! (policy-of slot) as-data)]
                                               [slot {:sp sp :value decided}])))
                                   streaming)]
                  (swap! state assoc :streaming {} :parked parked :in-barrier? false)
                  (arrived!))
                (catch #?(:clj Throwable :cljs :default) e (fail! e))))]
      (try
        (vreset! handler-table
                 {sp/any-site
                  (fn [s]
                    (if (nil? (slot-of (:savepoint/world s)))
                      (spawn! s)
                      (run-site! s)))
                  sp/result-site
                  (fn [{world :savepoint/world result :savepoint/payload}]
                    (if-let [slot (slot-of world)]
                      (let [stage (stage-of world)]
                        (swap! state assoc-in [:done slot] {:sample (sample-of world result)
                                                            :log-weight (weight-of world)
                                                            :stage stage})
                        ;; the Sample holds what the measure needs; give the
                        ;; world back now instead of holding every finished
                        ;; particle until the session closes
                        (sp/release-world! session world)
                        (if batch
                          (batch-finished! stage)
                          (arrived!)))
              ;; a program without savepoints: one deterministic particle
                      (finish! on-done (m/empirical (vec (repeat n [(sample-of world result) 0.0]))))))
                  sp/error-site
                  (fn [{error :savepoint/payload}] (fail! error))
                  ;; a particle abandoned by this controller ends quietly; a
                  ;; world given back by its owner (the inference cancelled)
                  ;; stops it
                  sp/abandoned-site (fn [e] (when (lt/released-end? e) (fail! (:savepoint/payload e))))})
        (if adopt
          ;; a copy of another population at a stream barrier: every waiting
          ;; particle's world is forked and continues under this controller
          (let [{:keys [streaming done log-z history]} (:population adopt)
                slots (vec (keys streaming))]
            ((all-forked fork-particle! (mapv streaming slots))
             (fn [children]
               (doseq [[slot child] (map vector slots children)]
                 (spindel/update-in-world! (:savepoint/world child) [:inference :slot] (constantly slot))
                 (sp/install-handlers! (:savepoint/world child) @handler-table))
               (swap! state assoc
                      :streaming (zipmap slots children)
                      :done done :log-z log-z :history history
                      :in-barrier? true :idle? true)
               (idle! (measure @state)))
             fail!))
          (let [start! #(do (sp/install-handlers! root @handler-table)
                            (sp/start! session model))]
            (if (and retained rejuvenate)
              ;; `::retained-paths` hands in the backward pass's outcome:
              ;; for tests that enumerate the two halves of a sweep apart
              ((if-let [paths (::retained-paths opts)]
                 (fn [resolve _] (resolve paths))
                 (retained-stages model retained policy rejuvenate anchor? lag seed executor opts))
               (fn [paths]
                 (try
                   (reset! stages paths)
                   (reset! retained-now (retained-policy (get paths 1 retained) policy))
                   (start!)
                   (catch #?(:clj Throwable :cljs :default) e (fail! e))))
               fail!)
              (start!))))
        (catch #?(:clj Throwable :cljs :default) e
          (log/error :smc/start-failed {:error e})
          (fail! e)))
      {:supply! supply!
       :close! close!
       ;; an independent copy of the population waiting at its stream sites:
       ;; a controller of its own in the same session
       ;; not with anchors (siblings would share them), a retained path (two
       ;; conditional filters on one reference) or copied worlds
       :fork (when forkable?
               (fn [callbacks]
                 (let [st @state]
                   (when-not (:idle? st)
                     (throw (ex-info "Only a population waiting at stream sites can be forked"
                                     {:type ::fork-while-running})))
                   (swap! leases inc)
                   (run-particles nil n
                                  (assoc opts :adopt {:owned-root? owned-root? :session session :leases leases
                                                      :seed (sp/derive-seed seed ::fork (swap! forks inc))
                                                      :barriers @barriers
                                                      :population st})
                                  callbacks))))})))

(defn smc
  "Run `model` (a function creating a task) with `n` particles. Options: `:resample-threshold`
  (ESS fraction, default 0.5; the ESS never exceeds N, so ##Inf resamples
  at every barrier, as conditional SMC does), `:policy` (an `foerster.runtime.trace/policy`,
  default the prior with no options), `:executor` for the root world,
  `:root` a caller-owned world to run in instead of a fresh one, `:copy? true` to make
  particles with `org.replikativ.spindel.savepoint/copy!`. A live publication
  must be armed and its run must hold no other resource. The session opens
  on the owner world with `org.replikativ.spindel.savepoint/open!` and the
  session options `:seed` and `:handlers`.

  `:retained` {address value} makes it CONDITIONAL SMC (particle Gibbs):
  particle 0 follows those choices, every barrier resamples, and particle 0
  keeps its own lineage while the other n−1 draw their ancestors. With
  `:ancestor-sampling? true` particle 0 instead redraws its ancestor at every
  barrier, ∝ w_i · p(retained future | particle i's past), the future scored
  by replaying each particle in a fork on the retained values (PGAS).

  Resample-move: `:anchors` keeps an anchor at latent sites — `:all`,
  `{:lag L}` (those of the last L barriers), a set of addresses, or a
  predicate of the savepoint — and `:rejuvenate {:moves m :propose p}` makes
  every particle take m Metropolis-Hastings moves after each resampling,
  each replaying from an anchor up to the particle's current barrier (`p` a
  `foerster.proposal`, default the prior). `:rejuvenate {:moves m :kernel
  k}` makes m iterations of a Markov kernel instead (`foerster.moves.kernel`:
  any fixed kernel, `cycle` and `mixture` included; not with `:retained`).
  The moves leave the target up to that barrier invariant, so the weights
  and the evidence estimate are unchanged. Not in copied worlds. With `:retained`
  the retained particle moves too, exactly: its trajectory is the state
  after each barrier's move, and its state before is drawn backwards
  through the move (`retained-stages`); not with `:ancestor-sampling?`.
  The measure's `:rejuvenation` counts `:moves`, `:accepted` and
  `:max-anchors`, the most anchors alive at a barrier.

  SMCP3 (Lew et al. 2023): `:smcp3` a pair (`foerster.moves.pair`: {:forward
  K :backward L}, or an involutive move made one by `pair/from-involution`)
  gives each live particle parked at a barrier a move before the resampling
  decision. `(K choices trace)` — the particle's `foerster.runtime.trace/choices` and
  its partial trace — returns `{:updates {address value} :log-q lq :reverse
  u' :log-jacobian lj}`: new values for some latent sites (earlier ones
  included, so K may revise the past), the log density of K's own random
  choices, the auxiliary value the backward kernel would draw to go back, and
  the log |Jacobian| of its deterministic map (required; 0.0 for a discrete
  or volume-preserving move such as a random walk). `(L choices'
  u')` is the log density of that reverse draw given the new choices. The
  particle is replayed from the earliest updated site (it needs an anchor
  there, `:anchors`) to its barrier. For a fixed set of sites the previous
  weight is multiplied by p_t(x')·L(u'|x')·|J| / (p_{t-1}(x)·q(z|x)·K(u|x,z)).
  z denotes any provisional draws between barriers under their actual
  proposal q. Replay also scores fresh and discarded draws. A zero likelihood
  at the provisional state does not preclude a valid move. K draws in the
  particle's stream. See `pair/program` for automatically scored proposals
  and optional round-trip checks, and `pair/affine` for fixed affine maps.
  Use `:fresh` worlds and a policy made with `foerster.runtime.trace/policy`.

  `:enumerate plan` (`foerster.analysis.derive/plan` of the model's site graph) sums
  out the finite latent sites the plan names where they are drawn: the
  particle is forked once per value, each fork scores the value and the
  observations that read it, and the particle continues with one value drawn
  in proportion to its fork's weight, weighted by their sum (the fully
  adapted proposal for that site). Its weight is then the marginal over the
  site, and the site's value an exact draw from its conditional. The code
  between the site and its last observation runs once per value more. Not
  with `:retained`, `:anchors`, `:rejuvenate`, `:smcp3`, `:copy?` or
  `:batch`.

  `:resampling` is `:systematic` (default), `:stratified`, `:residual` or
  `:multinomial` (`foerster.weights/resample`). The measure's `:history` has a map per
  barrier: `:ess` before resampling, `:resampled?`, `:log-mean-weight` (the
  barrier's factor of the evidence) and, with `:genealogy? true`, the
  `:ancestors` each slot was resampled from.

  Resolves an `EmpiricalMeasure` of `Sample`s (result + trace) whose
  `log-marginal` is the SMC evidence estimate. A model with stream sites
  runs with `stream` instead."
  [model n & [opts]]
  (fn [resolve reject]
    (let [[resolve reject] [resolve reject]]
      (run-particles model n opts
                     {:on-done resolve
                      :on-error reject}))))

(defn- stream-steps
  "The step interface of a streaming controller made by `(start callbacks)`
  (see `stream`). A controller may declare itself idle while it is being
  made (the program runs to its first stream site at once); that step is
  delivered once the controller is known, so a push from its callback finds
  it."
  [start]
  (fn [resolve reject]
    (let [waiting (atom [resolve reject])
          take-waiting! (fn []
                          (let [[before _] (swap-vals! waiting #(when (= :closed %) :closed))]
                            (when (vector? before) before)))
          ;; {:controller c} once made; {:deferred thunk} a step that came first
          cell (atom {})
          controller #(:controller @cell)
          close! (fn [then]
                   (let [[pending _] (reset-vals! waiting :closed)]
                     ((:close! (controller))
                      (fn []
                        (try
                          (when (vector? pending)
                            (binding [pcps/*in-trampoline* false]
                              (pcps/invoke-continuation (second pending) (lt/cancelled-ex))))
                          (finally
                            (binding [pcps/*in-trampoline* false]
                              (pcps/invoke-continuation then))))))))
          step (fn [done? m]
                 (let [deliver
                       (fn []
                         (when-let [[res _] (take-waiting!)]
                           (res (cond-> {:measure m :done? done?
                                         :close (fn [] (close! (fn [])))
                                         :close-operation (fn [resolve _] (close! #(resolve nil)))}
                                  (not done?)
                                  (assoc :push (fn [y]
                                                 (fn [res' rej']
                                                   (let [[before _] (swap-vals! waiting #(if (= :closed %) % [res' rej']))]
                                                     (if (= :closed before)
                                                       (rej' (lt/cancelled-ex))
                                                       ((:supply! (controller)) y)))))
                                         :fork (when (:fork (controller))
                                                 (fn []
                                                   (stream-steps (fn [callbacks]
                                                                   ((:fork (controller)) callbacks))))))))))
                       [before _] (swap-vals! cell (fn [c] (if (:controller c) c (assoc c :deferred deliver))))]
                   (when (:controller before) (deliver))))
          made (start {:on-idle #(step false %)
                       :on-done #(step true %)
                       :on-error (fn [e] (when-let [[_ reject] (take-waiting!)] (reject e)))})
          [before _] (swap-vals! cell assoc :controller made)]
      (when-let [deferred (:deferred before)] (deferred)))))

(defn stream
  "Online SMC: `model` marks the sites whose values arrive from outside as
  stream sites — `(sample (normal x 1) :id [:y t] :stream true)` — and
  particles run until each waits at its next one. Resolves a step

    {:measure  the posterior over the trajectories so far
     :push     (fn [y]) -> CPS resolving the next step, after every particle
               scored y at its stream site, the population was resampled as
               needed, and each ran on to its next stream site (or returned)
     :done?    true once every particle has returned (no :push then)
     :fork     (fn []) -> CPS resolving the step of an independent copy of
               the population: every waiting particle's world is forked, and
               the copy is pushed, resampled and closed on its own (absent
               with `:anchors`, `:retained` or copied worlds)
     :close    (fn []) requesting cleanup
     :close-operation CPS operation joining cleanup, including release of
                a fresh root when its last controller closes}

  Each push costs the particles' work up to their next stream site; nothing
  already seen is re-run. `opts` as for `smc`, and

    :retain  :all (default): the measure is over the whole trajectories.
             {:last k}: each particle keeps the sites of its last k stream
             steps — a step ends at a stream site, so with k = 1 the step
             just observed (the state it observed, the observation, what
             followed) and what the particle drew since — and the measure's
             :history its last k barriers. The measure is then over those
             sites, its marginals the filtering (k = 1) or fixed-lag
             smoothing marginals, and a site older than the window reads
             nil. :filtering is {:last 1}. No draw changes. Not with
             :anchors, :rejuvenate, :smcp3 or :retained, which read the
             whole trajectory."
  [model n & [opts]]
  (cursor/operation (stream-steps (fn [callbacks] (run-particles model n opts callbacks)))))

;; =============================================================================
;; Particle MCMC on savepoint SMC
;; =============================================================================

(defn- particle-chain [method roles model n iterations opts]
  (method
   (fn [key retained seed]
     (smc model n (cond-> (assoc opts :seed (sp/derive-seed seed ::sweep key))
                    retained (assoc :retained retained))))
   iterations (merge {:seed (:seed opts) :first-iteration 1} roles)))

(defn pgibbs
  "Particle Gibbs over savepoint sweeps. Shared chain orchestration lives in
  particle-mcmc; conditional SMC retains its specialized frontier semantics."
  [model n iterations & [opts]]
  (particle-chain pmcmc/pgibbs {:pick-key ::pick :initial-pick 1 :pick-offset 1}
                  model n iterations opts))

(defn pgas
  "Particle Gibbs with ancestor sampling. Options as for pgibbs."
  [model n iterations & [opts]]
  (pgibbs model n iterations (assoc opts :ancestor-sampling? true)))

(defn pimh
  "Particle independent MH over savepoint sweeps. Options as for smc."
  [model n iterations & [opts]]
  (particle-chain pmcmc/pimh {:accept-key ::accept} model n iterations opts))
