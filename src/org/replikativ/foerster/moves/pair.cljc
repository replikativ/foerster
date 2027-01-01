(ns org.replikativ.foerster.moves.pair
  "Moves with auxiliary randomness, in one shape: a forward kernel that
  draws an auxiliary value and maps the state, and a backward kernel that
  scores the auxiliary value the reverse move would draw.

    forward   (fn [choices trace]) -> {:updates x' :log-q lq :reverse u'
                                       :log-jacobian lj}
              x' new values for some addresses (earlier ones included), lq
              the log density of the forward kernel's own draws, u' the
              auxiliary value the backward kernel would draw to go back, lj
              the log |det| of the deterministic map (0.0 for a discrete or
              volume-preserving move; required)
    backward  (fn [choices' u']) -> log L(u' ; x')

  `choices` is `foerster.runtime.trace/choices` ({address value}). The
  forward kernel draws from `foerster.random` (it runs in the particle's
  stream). A pair is SMCP3's move-reweight step (`foerster.inference.smc`,
  `:smcp3`) and a population transport (`foerster.program/transport-kernel`);
  an involutive MH move (`foerster.moves.involutive`) is the case whose map
  is an involution and whose backward kernel is the forward one, and
  `from-involution` makes it a pair. `program` scores named auxiliary draws and
  can check the inverse. `affine` computes the Jacobian for a fixed linear
  map plus translation. General maps must declare their Jacobian."
  (:require [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.moves.transform :as transform]))

(defrecord Pair [forward backward])

(defn pair
  "The move of `forward` and `backward` (see the namespace)."
  [forward backward]
  (when-not (and (ifn? forward) (ifn? backward))
    (throw (ex-info "A pair is a forward kernel and a backward kernel, both functions"
                    {:type ::invalid-pair})))
  (->Pair forward backward))

(defn pair?
  "Whether `x` is a pair, or a map with `:forward` and `:backward`
  functions (the shape SMCP3 and transport take)."
  [x]
  (or (instance? Pair x) (and (map? x) (ifn? (:forward x)) (ifn? (:backward x)))))

(defn check!
  "`x` if it is a pair, else an error naming `what` takes."
  [x what]
  (when-not (pair? x)
    (throw (ex-info (str what " takes a pair: {:forward (fn [choices trace]) :backward (fn [choices' u'])}"
                         " (foerster.moves.pair)")
                    {:type ::invalid-pair})))
  x)

(defn from-involution
  "The pair of an involutive move {:propose (fn [choices]) -> {:aux u :log-q},
  :log-q (fn [choices u]), :involution (fn [choices u]) -> {:choices x' :aux
  u' :log-jacobian l}}: forward draws u and applies the involution, backward
  is q at the new state. So one move serves as an MCMC move
  (`k/involutive-kernel`) and as an SMCP3 step. A reversible jump (an
  involution that names `:removed` sites) stays an MCMC move only."
  [{:keys [propose log-q involution]}]
  (when-not (and (ifn? propose) (ifn? log-q) (ifn? involution))
    (throw (ex-info "An involutive move is {:propose :log-q :involution}" {:type ::invalid-pair})))
  (pair (fn [choices _trace]
          (let [{u :aux lq :log-q} (propose choices)
                {x' :choices u' :aux lj :log-jacobian removed :removed} (involution choices u)]
            (when (seq removed)
              (throw (ex-info "A reversible-jump involution (:removed) is an MCMC move only"
                              {:type ::removed-sites :removed removed})))
            {:updates x' :log-q lq :reverse u' :log-jacobian lj}))
        (fn [choices' u'] (log-q choices' u'))))

(defn- execute
  "Run a proposal with a local draw function. With supplied choices,
  assess exactly those choices without drawing any randomness."
  [run supplied]
  (let [draws (volatile! {})
        score (volatile! 0.0)
        draw (fn [address law]
               (when (or (contains? @draws address)
                         (and supplied (not (contains? supplied address))))
                 (throw (ex-info "Duplicate or missing auxiliary choice"
                                 {:type ::invalid-auxiliary :address address})))
               (when (dist/law-identity? law)
                 (throw (ex-info "An auxiliary draw needs a density"
                                 {:type ::unscored-auxiliary :address address})))
               (let [v (if supplied (get supplied address) (dist/draw law))]
                 (vswap! draws assoc address v)
                 (vswap! score + (dist/draw-logpdf law v))
                 v))
        result (run draw)]
    (when (and supplied (not= (count @draws) (count supplied)))
      (throw (ex-info "Unused reverse choices" {:type ::invalid-auxiliary})))
    [result @draws @score]))

(defn program
  "A pair with automatic auxiliary proposal scores. Both programs call
  (draw address distribution) once per named auxiliary variable.
  (forward draw choices trace) returns {:updates ... :reverse {address value}
  :log-jacobian ...}. (backward draw new-choices) uses the supplied reverse
  values and draws no randomness. With :check? true it must return
  {:updates ... :reverse ...} reconstructing the original state and forward
  draws. This check assumes fixed latent addresses and tests the sampled
  round trip, not global invertibility."
  ([forward backward] (program forward backward {}))
  ([forward backward {:keys [check?] :as opts}]
   (when-not (and (ifn? forward) (ifn? backward)
                  (every? #{:check?} (keys opts))
                  (or (nil? check?) (boolean? check?)))
     (throw (ex-info "Expected two proposal programs and optional :check?" {:type ::invalid-program})))
   (pair
    (fn [x t]
      (let [[{:keys [updates reverse log-jacobian]} u score]
            (execute #(forward % x t) nil)]
        (when-not (and (map? updates) (map? reverse) (transform/finite-number? log-jacobian))
          (throw (ex-info "Expected :updates and :reverse maps and a :log-jacobian"
                          {:type ::invalid-program})))
        {:updates updates :log-jacobian log-jacobian :log-q score
         :reverse (if check? [reverse x u] reverse)}))
    (fn [x' payload]
      (let [[provided x u] (if check? payload [payload])
            [{:keys [updates reverse]} _ score] (execute #(backward % x') provided)]
        (when (and check?
                   (not (and (map? updates)
                             (= (set (keys x)) (set (keys x')))
                             (transform/same-value? x (merge x' updates))
                             (transform/same-value? u reverse))))
          (throw (ex-info "Backward program did not reconstruct state and auxiliary draws"
                          {:type ::round-trip})))
        score)))))

(defn affine
  "Deterministic pair on real-valued scalar latents in address order.
  Maps x to A x + b and computes log |det A| once. The caller ensures
  that the transformation covers the target support."
  [addresses matrix offset]
  (let [n (count addresses)]
    (when-not (and (pos? n) (= n (count (set addresses)) (count matrix) (count offset))
                   (every? transform/finite-number? offset)
                   (every? #(and (= n (count %)) (every? transform/finite-number? %)) matrix))
      (throw (ex-info "Expected distinct addresses, a square matrix and a matching offset"
                      {:type ::invalid-affine})))
    (let [lj (transform/log-abs-det matrix)]
      (when-not (transform/finite-number? lj)
        (throw (ex-info "Expected an invertible affine map" {:type ::invalid-affine})))
      (pair (fn [choices trace]
              (doseq [a addresses]
                (when-not (and (transform/finite-number? (get choices a))
                               (or (nil? trace)
                                   (dist/continuous? (get-in trace [:trace/entries a :note :dist]))))
                  (throw (ex-info "An affine move needs continuous scalar sites"
                                  {:type ::invalid-affine :address a}))))
              (let [x (mapv #(get choices %) addresses)
                    y (mapv (fn [row b] (reduce + b (map * row x))) matrix offset)]
                {:updates (zipmap addresses y) :log-q 0.0 :reverse nil :log-jacobian lj}))
            (constantly 0.0)))))
