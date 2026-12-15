(ns org.replikativ.foerster.moves.hmc
  "Hamiltonian Monte Carlo on block sites (`foerster.block`), within Gibbs.

  A block supplies the gradient of its log target; the move is spindel's. The
  momentum is drawn from the site's stream, leapfrog integrates with the
  block's `:value+grad`, and the endpoint is proposed by replaying the
  computation from the block site. It is accepted on the change of the FULL
  trace log joint plus the kinetic energy, not on the block's own value:

    log α = [log p(trace') − K(p')] − [log p(trace) − K(p)] + log q(rev)/q(fwd)

  where the last term, as in single-site MH (`trace/mh-log-ratio`), covers
  the sites the replay drew afresh or no longer reaches.

  Leapfrog is volume preserving and reversible for any position-dependent
  force, so the move is exact whatever the block's target covers. A block
  whose target misses factors its latents affect (a downstream observe, a
  dependent site) mixes worse, and the step says so: `:incomplete-target?`
  is true when the replay changed the log probability of anything outside the
  block."
  (:require [org.replikativ.foerster.moves.transition-context :as tc]
            [org.replikativ.foerster.runtime.trace :as itrace]
            [org.replikativ.foerster.block :as block]
            [org.replikativ.foerster.random :as random]
            [org.replikativ.foerster.dist :as dist]))

(defn- kinetic [p] (* 0.5 (reduce + 0.0 (map #(* % %) p))))

(defn- axpy "a·x + y" [a x y] (mapv #(+ (* a %1) %2) x y))

(defn- finite-vector? [v] (every? #(not (or (NaN? %) (infinite? %))) v))

(defn- leapfrog
  "`steps` leapfrog steps of size `eps` from (q, p) under a fixed force."
  [grad q p eps steps]
  (loop [q q
         p (axpy (* 0.5 eps) (grad q) p)
         i 1]
    (let [q (axpy eps p q)]
      (cond
        (not (finite-vector? q)) [q p]
        (= i steps) [q (axpy (* 0.5 eps) (grad q) p)]
        :else (recur q (axpy eps (grad q) p) (inc i))))))

(defn block-site?
  "Whether the trace entry at `address` is a block site."
  [trace address]
  (block/block-dist? (get-in trace [:trace/entries address :note :dist])))

(defn- outside-block? [context trace proposed address]
  (let [joint-delta (- (tc/score context proposed) (tc/score context trace))
        score (tc/entry-score context)
        block-delta (- (if-let [entry (get-in proposed [:trace/entries address])]
                         (score entry) ##-Inf)
                       (score (get-in trace [:trace/entries address])))]
    (and (not (infinite? joint-delta))
         (> (Math/abs (- joint-delta block-delta)) 1e-9))))

(defn ^:no-doc trajectory-step
  "Internal HMC driver. The site adapter supplies a position, a deterministic
  force held fixed across replay in either direction, and a decoder. An optional fourth
  element describes grouped endpoints with :targets and :complete?. In
  that case decode returns an address map, and coverage is conservative. Only
  the trace and the momentum densities participate in acceptance."
  [trace {:keys [address step-size steps iteration]
          :or {step-size 0.1 steps 10 iteration 0} :as context} site]
  (fn [resolve reject]
    (try
      (tc/require-untempered! context :hmc)
      (let [[q0 grad decode group] (site (get-in trace [:trace/entries address]))
            p0 (random/in-world-stream
                (:trace/world trace) [::momentum address iteration]
                #(vec (repeatedly (count q0) (fn [] (dist/draw (dist/normal 0.0 1.0))))))
            [q1 p1] (leapfrog grad q0 p0 step-size steps)]
        (if-not (finite-vector? q1)
          (resolve {:trace trace :accepted? false :log-ratio ##-Inf :incomplete-target? (some? group)})
          (let [targets (if group (:targets group) #{address})
                values (when group (decode q1))
                move (tc/policy context targets
                                (fn [sp _]
                                  (let [a (:savepoint/address sp)]
                                    (when (contains? targets a)
                                      {:value (if group (values a) (decode q1)) :symmetric? true}))))]
            ((itrace/reexecute trace targets move (tc/replay-options context trace [::move address iteration]))
             (fn [proposed]
               (try
                 (let [valid? (and (not (:trace/error proposed)) (tc/at-frontier? context proposed)
                                   (or (nil? group) ((:complete? group) proposed values)))
                       incomplete? (or (some? group)
                                       (and valid? (outside-block? context trace proposed address)))
                       ;; the full MH ratio of the replay — sites it drew
                       ;; afresh or dropped enter as in single-site MH — plus
                       ;; the kinetic energy of the leapfrog endpoint
                       ratio (if-not valid?
                               ##-Inf
                               (+ (itrace/mh-log-ratio trace proposed (constantly 0.0) (::itrace/restart proposed) (tc/entry-score context) (::itrace/changed proposed))
                                  (- (kinetic p0) (kinetic p1))))
                       accept? (and (not (NaN? ratio))
                                    (or (>= ratio 0.0)
                                        (< (Math/log (random/in-world-stream
                                                      (:trace/world proposed) ::accept
                                                      random/uniform01))
                                           ratio)))]
                   (tc/settle! context trace proposed accept?)
                   (resolve {:trace (if accept? proposed trace)
                             :accepted? accept?
                             :log-ratio ratio
                             :incomplete-target? incomplete?}))
                 (catch #?(:clj Throwable :cljs :default) error
                   (reject error))))
             reject))))
      (catch #?(:clj Throwable :cljs :default) error
        (reject error)))))

(defn hmc-step
  "One HMC move of the block site at `address` of `trace`.

  Options: `:step-size`, `:steps` (leapfrog steps), `:iteration`,
  `:constraints` (the chain's conditioning, as for `mh-step`). Returns a CPS
  operation resolving {:trace :accepted? :log-ratio :incomplete-target?}."
  [trace {:keys [address] :as context}]
  (trajectory-step
   trace context
   (fn [{q :value {dist :dist} :note}]
     (when-not (block/block-dist? dist)
       (throw (ex-info "HMC moves block sites only"
                       {:type ::not-a-block :address address})))
     [q #(second (block/value+grad dist %)) identity])))

(defn within-gibbs
  "A step for `foerster.runtime.trace/mh-chain` (`:step`): an HMC move of every
  block site (those `:only` names, when given), then, with `:others?` (the
  default), one single-site MH move of a latent that is not a block site, if
  there is one. `opts`: `:step-size`, `:steps`, `:only`, `:others?`.
  Resolves the step with `:moves` (how many moves it made) and
  `:accepted-moves`; the step as a whole is `:accepted?` when any of them
  was."
  [{:keys [step-size steps only others?] :or {others? true} :as opts}]
  (fn [trace {:keys [iteration] :as chain-opts}]
    (fn [resolve reject]
      (let [blocks (filterv #(and (block-site? trace %) (or (nil? only) (only %)))
                            (itrace/latent-addresses trace))]
        (letfn [(others [t] (vec (remove #(block-site? t %) (itrace/latent-addresses t))))
                (go [t [address & more] moves accepted incomplete?]
                    (if address
                      ((hmc-step t (merge chain-opts opts {:address address :iteration iteration
                                                           :step-size step-size :steps steps}))
                       (fn [r]
                         (when-let [visit (:on-visit chain-opts)] (visit r))
                         (go (:trace r) more (inc moves) (if (:accepted? r) (inc accepted) accepted)
                             (or incomplete? (:incomplete-target? r))))
                       reject)
                      (let [done (fn [t moves accepted]
                                   (resolve {:trace t :accepted? (pos? accepted)
                                             :moves moves :accepted-moves accepted
                                             :incomplete-target? incomplete?}))]
                        (if (and others? (seq (others t)))
                          ((itrace/mh-step t (assoc chain-opts
                                                    :select (fn [t' _]
                                                              {:targets #{(random/pick-uniformly (others t'))}
                                                               :log-selection #(- (Math/log (double (count (others %)))))})))
                           (fn [r]
                             (when-let [visit (:on-visit chain-opts)] (visit r))
                             (done (:trace r) (inc moves) (if (:accepted? r) (inc accepted) accepted)))
                           reject)
                          (done t moves accepted)))))]
          (go trace blocks 0 0 false))))))
