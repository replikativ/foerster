(ns org.replikativ.foerster.moves.block-mh
  "Random-walk Metropolis on block sites (`foerster.block`), run on the
  block's θ vector: a move takes several Gaussian steps against the block's
  own density and writes the result back to the trace once, as NUTS does
  (`foerster.moves.nuts`), so the trace replay is paid per move rather than per
  density evaluation.

  The density is the block's target, or at temperature β the geometric path
  q^(1-β)·t^β from its draw density q to its target t (tempered SMC,
  `foerster.inference.tempering`). The block's target must be the complete conditional
  of its latents: a write-back that changes the log probability of anything
  outside the block is refused (`::incomplete-target`).

  `within-gibbs` is the step of the random-walk MH kernel: block sites move
  this way, with per-coordinate scales adapted during the chain's `:burn`
  iterations (a diagonal adaptive Metropolis whose overall scale steers the
  acceptance rate toward 0.234), then one single-site random-walk move of a
  latent that is not a block site, if there is one. A trace without block
  sites makes the same moves as before."
  (:require [org.replikativ.foerster.proposal :as proposal]
            [org.replikativ.foerster.moves.transition-context :as tc]
            [org.replikativ.foerster.block :as block]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.random :as random]
            [org.replikativ.foerster.runtime.trace :as itrace]
            [org.replikativ.spindel.savepoint :as sp]
            [org.replikativ.spindel.trace :as trace]))

(defn block-site? [trace address]
  (block/block-dist? (get-in trace [:trace/entries address :note :dist])))

(defn density
  "The log density a move of a block site with law `dist` targets: its target
  t, or at temperature `beta` the path q^(1-β)·t^β from its draw density q."
  [dist beta]
  (if (nil? beta)
    #(dist/logpdf dist %)
    (fn [theta]
      (let [lq (dist/-draw-logpdf dist theta)]
        (if (zero? beta) lq (+ lq (* beta (- (dist/logpdf dist theta) lq))))))))

(defn walk
  "`steps` random-walk Metropolis steps from `q0` against the log density `f`,
  coordinate j stepping by `scales`[j] standard normals. `lp0`, when given,
  is f(q0), which the walk then does not evaluate again: a chain of walks
  carries the :lp of one into the next. Resolves {:q final :accepted k
  :lp f(final)}."
  ([f q0 scales steps] (walk f q0 scales steps nil))
  ([f q0 scales steps lp0]
   (loop [i 0 q (vec q0) lp (if (some? lp0) lp0 (f q0)) accepted 0]
     (if (= i steps)
       {:q q :accepted accepted :lp lp}
       (let [q' (mapv (fn [x s] (+ x (* s (dist/draw (dist/normal 0.0 1.0))))) q scales)
             lp' (f q')
             u (dist/draw (dist/uniform 0.0 1.0))]
         (if (and (== lp' lp') (< (Math/log u) (- lp' lp)))
           (recur (inc i) q' lp' (inc accepted))
           (recur (inc i) q lp accepted)))))))

(defn- write-back
  "Replay `trace` with the block site at `address` set to `q` (a symmetric
  move, at `beta` when tempering); resolves the new trace. The old trace's
  worlds are given back unless `keep-old?` (its owner releases them, as
  tempered SMC does for particles that share an ancestor)."
  [trace address q beta context]
  (fn [resolve reject]
    (let [context (cond-> context (some? beta) (assoc :temperature beta))
          move (tc/policy context #{address} (fn [sp _] (when (= address (:savepoint/address sp))
                                                          {:value q :symmetric? true})))]
      ((itrace/reexecute trace #{address} move (tc/replay-options context trace [::move address (:key context)]))
       (fn [proposed]
         (try
           (when (or (:trace/error proposed) (not (tc/at-frontier? context proposed)))
             (trace/release! proposed trace)
             (throw (ex-info "Block replay failed or left its declared frontier"
                             {:type ::invalid-replay :address address} (:trace/error proposed))))
           (let [entry-score (tc/entry-score context)
                 joint (- (tc/score context proposed) (tc/score context trace))
                 own (- (entry-score (get-in proposed [:trace/entries address]))
                        (entry-score (get-in trace [:trace/entries address])))]
             (when (or (:trace/error proposed) (> (Math/abs (double (- joint own))) 1e-6))
               (let [e (tc/incomplete-target "A random-walk block move" ::incomplete-target context trace proposed address (- joint own))]
                 (trace/release! proposed trace)
                 (throw e)))
             (tc/settle! context trace proposed true)
             (resolve proposed))
           (catch #?(:clj Throwable :cljs :default) e (reject e))))
       reject))))

(defn move
  "One block move of the site at `address`: `steps` random-walk steps of
  `scales` against its density at `beta` (nil: untempered), drawing from the
  stream keyed by `key`, then one write-back (`keep-old?` as for it).
  Resolves {:trace :accepted :steps}; the trace is unchanged when no step was
  accepted."
  [trace address {:keys [beta scales steps key] :as context}]
  (fn [resolve reject]
    (try
      (let [{q0 :value {d :dist} :note} (get-in trace [:trace/entries address])
            {:keys [q accepted]} (random/in-world-stream (:trace/world trace) [::move address key]
                                                         #(walk (density d beta) q0 scales steps))]
        (if (zero? accepted)
          (resolve {:trace trace :accepted 0 :steps steps})
          ((write-back trace address q beta context)
           (fn [t] (resolve {:trace t :accepted accepted :steps steps}))
           reject)))
      (catch #?(:clj Throwable :cljs :default) e (reject e)))))

;; -----------------------------------------------------------------------------
;; Delayed acceptance: a coarse density screens, the program decides
;; -----------------------------------------------------------------------------

(defn da-move
  "One two-stage delayed-acceptance move of the block site at `address`
  (Christen & Fox 2005; Lykkegaard et al. 2023, Lemma 2.4): `steps` random-walk
  steps of `scales` against the COARSE log density `coarse` of θ, then one
  replay of the program from the site with the subchain's end state, accepted
  on the program's own MH ratio less the coarse density's change:

    log α = [log π(x') − log π(x)] − [coarse(θ') − coarse(θ)]

  π is the program's joint (`foerster.runtime.trace/mh-log-ratio`, which also scores
  any site the replay reaches afresh). The subchain is reversible for the
  coarse density, so the move leaves the PROGRAM's posterior invariant
  whatever `coarse` is: a poor coarse density costs acceptance, not
  exactness. The coarse density never enters a trace. As in
  `foerster.runtime.trace/mh-step`, the replay repeats the chain's `:policy-options`
  and `:constraints` and stops at `:until`. Resolves {:trace :accepted?
  :screened}: `:screened` true when the subchain did not move and the
  program was not run."
  [trace address {:keys [coarse scales steps key until] :as context}]
  (fn [resolve reject]
    (try
      (tc/require-untempered! context :delayed-acceptance)
      (let [q0 (get-in trace [:trace/entries address :value])
            _ (let [c0 (coarse q0)]
                ;; outside the coarse support the subchain cannot leave and
                ;; the correction is infinite: the chain would freeze
                (when-not (and (number? c0) (< ##-Inf c0 ##Inf))
                  (throw (ex-info "The coarse density must be positive wherever the program's posterior is: it is not finite at the chain's state"
                                  {:type ::coarse-support :address address :coarse c0}))))
            {:keys [q accepted]} (random/in-world-stream (:trace/world trace) [::da-walk address key]
                                                         #(walk coarse q0 scales steps))]
        (if (zero? accepted)
          (resolve {:trace trace :accepted? false :screened true})
          (let [move (tc/policy context #{address} (fn [s _]
                                                     (when (= address (:savepoint/address s))
                                                       {:value q :symmetric? true})))]
            ((itrace/reexecute trace #{address} move
                               (cond-> (tc/replay-options context)
                                 (sp/seed (:trace/world trace))
                                 (assoc :seed (sp/derive-seed (sp/seed (:trace/world trace)) ::da-move [address key]))))
             (fn [proposed]
               (try
                 (let [ratio (if (or (:trace/error proposed)
                                     ;; a partial move must end where the trace did
                                     (and until (not (:trace/pending proposed))))
                               ##-Inf
                               (- (itrace/mh-log-ratio trace proposed (constantly 0.0) (::itrace/restart proposed) (tc/entry-score context) (::itrace/changed proposed))
                                  (- (coarse q) (coarse q0))))
                       accept? (and (== ratio ratio)
                                    (or (>= ratio 0.0)
                                        (random/in-world-stream (:trace/world proposed) [::da-accept address key]
                                                                #(random/accept-log? ratio))))]
                   (tc/settle! context trace proposed accept?)
                   (resolve {:trace (if accept? proposed trace) :accepted? accept? :screened false}))
                 (catch #?(:clj Throwable :cljs :default) e (reject e))))
             reject))))
      (catch #?(:clj Throwable :cljs :default) e (reject e)))))

(defn delayed-acceptance
  "A step for `foerster.runtime.trace/mh-chain` (`:step`): a delayed-acceptance move
  (`da-move`) of every block site that `coarse` ({address (fn [θ] log
  density)}) names, then one single-site random-walk MH move of another
  latent, if there is one. `opts`: `:scales` (per coordinate, or one number
  for all), `:steps` (coarse steps per move; default the dimension),
  `:step-size` for the single-site moves. Scales are fixed: an adapted
  subchain would break the move's reversibility."
  [{:keys [coarse scales steps step-size] :or {step-size 0.1}}]
  (let [propose (proposal/random-walk step-size)
        ;; the order of the moves is fixed, never read off the state: a
        ;; block an earlier move brings into the program is moved in its turn
        order (vec (keys coarse))]
    (fn [trace {:keys [iteration] :as chain-opts}]
      (fn [resolve reject]
        (let [named order]
          (letfn [(others [t] (vec (remove #(contains? coarse %) (itrace/latent-addresses t))))
                  (go [t [address & more] moves accepted screened]
                      (cond
                        ;; an earlier accepted move may have taken this site
                        ;; out of the program's path
                        (and address (not (some #{address} (itrace/latent-addresses t))))
                        (go t more moves accepted screened)

                        address
                        (let [dim (count (get-in t [:trace/entries address :value]))
                              sc (if (number? scales) (vec (repeat dim scales)) (vec scales))
                              _ (when-not (= dim (count sc))
                                  (throw (ex-info "One scale per coordinate of the block, or one number for all"
                                                  {:type ::scales-dimension :address address
                                                   :dimension dim :scales (count sc)})))]
                          ((da-move t address (merge (select-keys chain-opts tc/keys)
                                                     {:coarse (get coarse address) :scales sc
                                                      :steps (or steps dim) :key [iteration]}))
                           (fn [{t' :trace a? :accepted? s? :screened :as r}]
                             (when-let [visit (:on-visit chain-opts)] (visit r))
                             (go t' more (inc moves) (if a? (inc accepted) accepted)
                                 (if s? (inc screened) screened)))
                           reject))

                        :else
                        (let [done (fn [t moves accepted]
                                     (resolve {:trace t :accepted? (pos? accepted) :moves moves
                                               :accepted-moves accepted :screened screened}))]
                          (if (seq (others t))
                            ((itrace/mh-step t (assoc chain-opts :propose propose
                                                      :select (fn [t' _]
                                                                {:targets #{(random/pick-uniformly (others t'))}
                                                                 :log-selection #(- (Math/log (double (count (others %)))))})))
                             (fn [r]
                               (when-let [visit (:on-visit chain-opts)] (visit r))
                               (done (:trace r) (inc moves) (+ accepted (if (:accepted? r) 1 0))))
                             reject)
                            (done t moves accepted)))))]
            (go trace named 0 0 0)))))))

;; -----------------------------------------------------------------------------
;; Adaptation: diagonal adaptive Metropolis during burn-in
;; -----------------------------------------------------------------------------

(def ^:private target-acceptance 0.234)

(defn- adapt
  "The adaptation state after an iteration that visited `q` and accepted
  `rate` of its steps: running moments of q (Welford) and a log overall scale
  moved toward the target acceptance with step 1/(i+1)^0.6."
  [{:keys [n mean m2 log-lambda] :as st} iteration q rate]
  (let [n' (inc n)
        delta (mapv - q mean)
        mean' (mapv (fn [mu d] (+ mu (/ d n'))) mean delta)
        m2' (mapv (fn [s d x mu'] (+ s (* d (- x mu')))) m2 delta q mean')]
    (assoc st :n n' :mean mean' :m2 m2'
           :log-lambda (+ log-lambda (/ (- rate target-acceptance)
                                        (Math/pow (inc iteration) 0.6))))))

(defn- scales
  "Per-coordinate step sizes: the overall scale times each coordinate's
  sample standard deviation once there are enough draws, else the initial
  step size."
  [{:keys [n m2 log-lambda step-size]}]
  (let [lambda (Math/exp log-lambda)]
    (mapv (fn [s] (if (> n 10)
                    (* lambda (Math/sqrt (max (/ s (dec n)) 1e-12)))
                    (* lambda step-size)))
          m2)))

(defn within-gibbs
  "A step for `foerster.runtime.trace/mh-chain` (`:step`): a block move of every block
  site, then one single-site random-walk MH move of a latent that is not a
  block site, if there is one. Per-coordinate scales adapt during the first
  `:burn` iterations and are fixed after. `opts`: `:step-size` (the initial
  and single-site scale), `:burn`, `:steps` (random-walk steps per block
  move; default the block's dimension)."
  [{:keys [step-size burn steps] :or {burn 0}}]
  (let [adaptation (atom {})
        propose (proposal/random-walk step-size)]
    (fn [trace {:keys [iteration adaptation-iteration] :as chain-opts}]
      (fn [resolve reject]
        (let [local-iteration (or adaptation-iteration iteration)
              latents (itrace/ordered-latent-addresses trace)
              blocks (filterv #(block-site? trace %) latents)]
          (letfn [(others [t] (vec (remove #(block-site? t %) (itrace/ordered-latent-addresses t))))
                  (go [t [address & more] moves accepted]
                      (if address
                        (let [dim (count (get-in t [:trace/entries address :value]))
                              st (or (get @adaptation address)
                                     {:n 0 :mean (vec (repeat dim 0.0)) :m2 (vec (repeat dim 0.0))
                                      :log-lambda (Math/log (/ 2.38 (Math/sqrt dim)))
                                      :step-size step-size})
                              k (or steps dim)]
                          ((move t address (merge (select-keys chain-opts tc/keys)
                                                  {:scales (scales st) :steps k :key [iteration]}))
                           (fn [{t' :trace n-accepted :accepted :as r}]
                             (when-let [visit (:on-visit chain-opts)] (visit r))
                             (when (< local-iteration burn)
                               (swap! adaptation assoc address
                                      (adapt st local-iteration (get-in t' [:trace/entries address :value])
                                             (/ (double n-accepted) k))))
                             (when-not (contains? @adaptation address)
                               (swap! adaptation assoc address st))
                             (go t' more (inc moves) (+ accepted (if (pos? n-accepted) 1 0))))
                           reject))
                        (let [done (fn [t moves accepted]
                                     (resolve {:trace t :accepted? (pos? accepted) :moves moves
                                               :accepted-moves accepted}))]
                          (if (seq (if (empty? blocks) latents (others t)))
                            ((itrace/mh-step t (cond-> (assoc chain-opts :propose propose)
                                                 (seq blocks)
                                                 (assoc :select (fn [t' _]
                                                                  {:targets #{(random/pick-uniformly (others t'))}
                                                                   :log-selection #(- (Math/log (double (count (others %)))))}))))
                             (fn [r]
                               (when-let [visit (:on-visit chain-opts)] (visit r))
                               (done (:trace r) (inc moves) (+ accepted (if (:accepted? r) 1 0))))
                             reject)
                            (done t moves accepted)))))]
            (go trace blocks 0 0)))))))
