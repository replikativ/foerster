(ns org.replikativ.foerster.moves.involutive
  "Involutive MCMC over savepoint traces (Neklyudov et al. 2020; Gen's
  `involutive_mh`).

  A move draws auxiliary variables u ~ q(· ; x) from the current choices x,
  maps (x, u) through an involution h to (x', u'), replays the program with
  x', and accepts with

    log α = log p(x') − log p(x) + log q(u' ; x') − log q(u ; x) + log |det ∂h/∂(x,u)|

  Random-walk, scale, swap and data-driven moves are all such pairs (q, h).
  The Jacobian term is the caller's (`:log-jacobian` from the involution,
  required; 0.0 for a discrete or volume-preserving map);
  `fd-log-jacobian` computes it numerically for real-valued maps — raster's AD
  is the intended replacement.

  Moves may change the set of sites (reversible jump; Green 1995): the
  involution sets the sites of the new dimension through `:choices` (new
  addresses included) and names under `:removed` the sites whose values it
  moved into the auxiliary variables — those are part of the state, not
  dropped. A site the replay reaches afresh without the involution setting
  it is drawn from its prior, and one it no longer reaches and that is not
  `:removed` is dropped, both scored as in single-site MH."
  (:require [is.simm.partial-cps.async :as pcps]
            [org.replikativ.foerster.runtime.trace :as itrace]
            [org.replikativ.foerster.moves.transport :as transport]
            [org.replikativ.foerster.random :as random]
            [org.replikativ.foerster.runtime.choice :as choice]
            [org.replikativ.foerster.runtime.region :as region]
            [org.replikativ.spindel.savepoint :as savepoint]
            [org.replikativ.spindel.core :as spindel]))

(defn- scored-entry [entries address]
  (let [entry (get entries address)
        site (:site entry)]
    (when (or (= site itrace/choose-site) (= site itrace/factor-site))
      entry)))

(defn ^:no-doc replay-terms
  "log q(old | new) − log q(new | old) for the sites outside the involution:
  Σ, over the latents of `old` the replay dropped (and the involution did not
  move into its auxiliaries, `removed`), of the density a reverse replay
  would draw them with, minus Σ, over the latents `new` drew afresh, of the
  density they were drawn with (`:log-proposal`: the site's prior, its
  `:proposal` or a block's :sample). −∞ when the replay redrew a value the
  reverse move would keep (`trace/irreversible-redraw?`)."
  [old new removed]
  (let [old-by (:trace/entries old)
        new-by (:trace/entries new)
        old-latents (itrace/ordered-latent-addresses old)
        new-latents (itrace/ordered-latent-addresses new)
        ;; A replay already carries its address index. Only a support redraw
        ;; needs the address attached to the entry for the reversibility check.
        redraws (keep (fn [address]
                        (let [entry (scored-entry new-by address)]
                          (when (and (:redrawn? (:note entry)) (scored-entry old-by address))
                            (assoc entry :address address))))
                      new-latents)]
    (if (itrace/irreversible-redraw? old-by redraws)
      ##-Inf
      (let [backward (reduce (fn [sum address]
                               (let [entry (get old-by address)
                                     note (:note entry)]
                                 (if (and (not (contains? removed address))
                                          (let [n (:note (scored-entry new-by address))]
                                            (or (nil? n)
                                                (and (not (identical? n note))
                                                     (not (:kept? n))
                                                     (not (:symmetric? n))))))
                                   (+ sum (itrace/redraw-log-density note (:value entry)))
                                   sum)))
                             0.0 old-latents)
            forward (reduce (fn [sum address]
                              (let [entry (get new-by address)
                                    note (:note entry)]
                                (if (and (not (:kept? note))
                                         (not (:symmetric? note))
                                         (not (identical? note (:note (scored-entry old-by address)))))
                                  (+ sum (:log-proposal note))
                                  sum)))
                            0.0 new-latents)]
        (- backward forward)))))

(defn- same-value? [a b]
  (cond (and (number? a) (number? b))
        (<= (Math/abs (- (double a) (double b)))
            (* 1e-9 (max 1.0 (Math/abs (double a)) (Math/abs (double b)))))
        (and (map? a) (map? b))
        (and (= (set (keys a)) (set (keys b))) (every? #(same-value? (get a %) (get b %)) (keys a)))
        (and (sequential? a) (sequential? b))
        (and (= (count a) (count b)) (every? true? (map same-value? a b)))
        :else (= a b)))

(defn- check-involution!
  "Apply `involution` to the new state (x', u') and require it to give back
  the old one: every address it sets must take its value in `x`, and the
  auxiliaries must come back as `u` (Gen's `check=true`)."
  [involution x u x' u']
  (let [{x'' :choices u'' :aux} (involution x' u')
        ;; an address of x must come back to its value; one only the new
        ;; state has (a site its replay drew) may pass through unchanged
        wrong (into {} (remove (fn [[a v]] (if (contains? x a)
                                             (same-value? v (get x a))
                                             (same-value? v (get x' a)))))
                    x'')]
    (when (or (seq wrong) (not (same-value? u u'')))
      (throw (ex-info "The move is not an involution: applying it twice does not return the state"
                      {:type ::not-an-involution
                       :choices wrong
                       :aux {:expected u :actual u''}})))))

(defn ^:no-doc log-acceptance-ratio
  "Common score and proposal accounting for an involutive transition."
  [old-joint new-joint replay-correction backward forward jacobian]
  (+ (- new-joint old-joint)
     replay-correction
     (- backward forward)
     jacobian))

(defn ^:no-doc accept? [ratio uniform!]
  (and (not (#?(:clj Double/isNaN :cljs js/isNaN) ratio))
       (or (>= ratio 0.0)
           (< (Math/log (uniform!)) ratio))))

(defn- proposal-input [trace spec choices]
  ;; The proposal summary shares its choice map while entries and order
  ;; are unchanged. A different kernel may have installed a new summary.
  (let [cached (::proposal-state trace)]
    (if (and (identical? spec (:spec cached))
             (identical? choices (:choices cached)))
      cached
      {:spec spec :choices choices :view ((:init spec) choices)})))

(defn step
  "One involutive MH move on `trace`.

    :propose    (fn [choices]) -> {:aux u :log-q log q(u ; x)}
    :log-q      (fn [choices u]) -> log q(u ; x), for the reverse move
    :involution (fn [choices u]) -> {:choices x' :aux u' :log-jacobian l
                                     :removed #{address}}
                where x' gives new values for some addresses of `choices`
                (or for addresses of a new dimension), and :removed names
                the sites of the old dimension it moved into u'
                (reversible jump; default none)
    :check?     apply the involution to the new state as well and require it
                to give back the old one (Gen's `check=true`); a debugging
                aid that costs one more involution per move
    :proposal-state
                optional immutable view for `:propose` and `:log-q`. Pure `:init`
                takes choices. Pure `:update` takes the old view, new choices and
                `{:added {address value}, :removed #{address}, :changed {address value}}`.
                It must yield the same proposal distribution as rebuilding with
                :init. Computing edits scans the active choices. Equal values
                with different identities may be reported as changed.
                The acceptance decision also settles the view. `:involution`
                continues to take choices.

  `choices` is `foerster.runtime.trace/choices` of the trace ({address value}).
  Resolves {:trace t :accepted? b :log-ratio r}; the loser's worlds are
  given back."
  [trace {:keys [propose log-q involution check? proposal-state]}]
  (pcps/async
   (let [region? (region/terminal? trace)
         trace (itrace/with-proposal-summary (cond-> trace region? region/next-attempt))
         x (itrace/choices trace)
         spec proposal-state
         current (when spec (proposal-input trace spec x))
         trace (cond-> trace current (assoc ::proposal-state current))
         world (:trace/world trace)
         move (if region? (region/attempt trace)
                  (get-in (spindel/update-in-world! world [:inference ::moves] (fnil inc 0)) [:inference ::moves]))
         seed (if region? (region/state-seed trace) (savepoint/seed world))
         {u :aux lq-fwd :log-q} (random/with-stream* seed [::aux move] #(propose (if current (:view current) x)))
         {x' :choices u' :aux lj :log-jacobian removed :removed}
         (transport/require-jacobian! (involution x u) "An involution")
         changed (into {} (remove (fn [[a v]] (and (contains? x a) (= v (get x a))))) x')
         entries (:trace/entries trace)
         observed (filter #(:observed? (:note (get entries %))) (keys changed))
         targets (set (filter #(contains? entries %) (keys changed)))]
     (when (seq observed)
       (throw (ex-info "An involution cannot change an observed site"
                       {:type ::observed-site :addresses (vec observed)})))
     (if (empty? targets)
       {:trace trace :accepted? false :log-ratio 0.0}
       (let [policy (itrace/policy {:keep? true ::choice/forced changed})
             opts (cond-> {::itrace/inline-observations? true ::itrace/proposal-summary? true}
                    (region/authorized? trace) (assoc ::itrace/regions? true)
                    region? (assoc :seed (savepoint/derive-seed seed ::candidate move)))
             candidate (pcps/await (itrace/reexecute trace targets policy opts))]
         (try
           (let [next-choices (when-not (:trace/error candidate) (itrace/choices candidate))
                 _ (when (and check? next-choices)
                     (check-involution! involution x u next-choices u'))
                 next-view (when (and current next-choices)
                             ((:update spec) (:view current) next-choices (itrace/choice-edits x next-choices)))
                 ratio (if (:trace/error candidate)
                         ##-Inf
                         (log-acceptance-ratio (itrace/log-joint trace) (itrace/log-joint candidate)
                                               (replay-terms trace candidate (set removed))
                                               (log-q (if current next-view next-choices) u') lq-fwd lj))
                 accepted? (accept? ratio #(if-let [seed (region/pending-seed candidate)]
                                             (random/with-stream* seed ::accept random/uniform01)
                                             (random/in-world-stream (:trace/world candidate) ::accept random/uniform01)))
                 settled (if accepted?
                           (let [candidate (region/accept! candidate)]
                             (itrace/release-against! trace candidate)
                             (if current
                               (assoc candidate ::proposal-state {:spec spec :choices next-choices :view next-view})
                               (dissoc candidate ::proposal-state)))
                           (do (itrace/release-against! candidate trace) trace))]
             {:trace settled :accepted? accepted? :log-ratio ratio})
           (catch #?(:clj Throwable :cljs :default) error
             (itrace/release-against! candidate trace)
             (throw error))))))))

;; =============================================================================
;; Numerical Jacobian
;; =============================================================================

(defn- log-abs-det
  "log |det A| by Gaussian elimination with partial pivoting."
  [rows]
  (let [n (count rows)]
    (loop [a (mapv vec rows) col 0 acc 0.0]
      (if (= col n)
        acc
        (let [pivot (apply max-key #(Math/abs (double (get-in a [% col]))) (range col n))
              a (if (= pivot col) a (assoc a col (a pivot) pivot (a col)))
              p (double (get-in a [col col]))]
          (if (zero? p)
            ##-Inf
            (recur (reduce (fn [a r]
                             (let [f (/ (get-in a [r col]) p)]
                               (assoc a r (mapv - (a r) (mapv #(* f %) (a col))))))
                           a (range (inc col) n))
                   (inc col)
                   (+ acc (Math/log (Math/abs p))))))))))

(defn fd-log-jacobian
  "log |det ∂f/∂v| at `v` by central differences, for `f` from vectors of
  reals to vectors of the same length."
  ([f v] (fd-log-jacobian f v 1e-6))
  ([f v eps]
   (let [n (count v)
         columns (for [j (range n)]
                   (let [h (* eps (max 1.0 (Math/abs (double (nth v j)))))
                         plus (f (update v j + h))
                         minus (f (update v j - h))]
                     (mapv #(/ (- %1 %2) (* 2 h)) plus minus)))]
     (log-abs-det (apply mapv vector columns)))))
