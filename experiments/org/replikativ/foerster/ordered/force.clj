(ns org.replikativ.foerster.ordered.force
  "An experimental one-coordinate HMC move. The proposal reads only the
  retained prefix of its own trace. Spindel replays the original model."
  (:require [org.replikativ.foerster.analysis :as analysis]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.moves.hmc :as hmc]
            [org.replikativ.foerster.moves.kernel :as k]
            [org.replikativ.foerster.ordered.regions :as regions]
            [org.replikativ.foerster.ordered.residual :as residual]
            [org.replikativ.foerster.runtime.region :as region]
            [org.replikativ.foerster.runtime.trace :as trace]
            [org.replikativ.spindel.savepoint :as savepoint]))

(defn- refuse [reason address]
  (throw (ex-info "Cannot bind a local HMC force" {:reason reason :address address})))

(defn plan
  "Select a single directly addressed sample. Static arguments are retained
  only if the region actually uses them. Locals require a recorded slot."
  [application address]
  (let [[model args] (or (analysis/application-parts application) (refuse :opaque-factory address))
        entries (regions/discover model)
        candidates (for [{:keys [score]} entries
                         [_ _ op] (second (:body score))
                         :when (= op [:lookup [:lit address]])] score)
        recorded (into {} (for [{:keys [binding recorded-at]} entries
                                :when (and binding recorded-at)]
                            [(into [:local] binding) recorded-at]))]
    (when-not (and (keyword? address) (= 1 (count candidates))) (refuse :ambiguous-target address))
    (let [score (first candidates)]
      {:address address :score score
       :sources (mapv (fn [[kind i :as slot]]
                        (case kind
                          :arg (let [x (args i)]
                                 (when-not (region/inert? x) (refuse :opaque-input address))
                                 [:constant x])
                          :local [:recorded (or (recorded slot) (refuse :missing-snapshot address))]))
                      (:params score))})))

(defn inputs
  "The replay starts at the target anchor. No suffix or other world may
  supply a capture, even if its site has the same name."
  [{:keys [address sources]} t]
  (let [entries (:trace/entries t)
        target (entries address)
        anchor (:savepoint target)
        order (:trace/order t)
        position (.indexOf ^java.util.List order address)]
    (when-not (and (trace/latent? target) anchor (savepoint/anchor? anchor)
                   (not (neg? position))
                   (double? (:value target)) (Double/isFinite (double (:value target)))
                   (dist/continuous? (get-in target [:note :dist])))
      (refuse :unsupported-target address))
    (mapv (fn [[kind x]]
            (case kind
              :constant x
              :recorded (let [entry (entries x)]
                          (when-not (and (< -1 (.indexOf ^java.util.List order x) position)
                                         (= trace/deterministic-site (:site entry))
                                         (get-in entry [:note :deterministic?]))
                            (refuse :not-in-prefix x))
                          (:value entry))))
          sources)))

(defn prepare
  "Compile on first use. Keep one immutable binding, never a trace or a
  checkpoint. A changed input identity requires a fresh binding. A changed
  layout fails closed. The backend returns :bind and :value+grad."
  [application address compile-series]
  (let [{:keys [score] :as p} (plan application address)
        last-binding (atom nil)]
    (fn [t]
      (let [xs (inputs p t)]
        (locking last-binding
          (let [{:keys [values executable]} @last-binding]
            (if (and executable (every? true? (map identical? values xs)))
              executable
              (let [segments (residual/specialize score xs 100000)
                    _ (when-not (= [address] (:addresses (first segments)))
                        (refuse :multiple-coordinates address))
                    bind (:bind executable)
                    bound (if bind (assoc (bind segments) :bind bind) (compile-series segments))]
                (reset! last-binding {:values xs :executable bound})
                bound))))))))

(defn kernel
  "A scalar HMC transition for a fixed address. Compose other moves for
  other latents. The partial force is never used to score acceptance."
  [iterations address bind-force {:keys [step-size steps] :or {step-size 0.1 steps 8} :as opts}]
  (when-not (and (pos-int? steps) (pos? step-size) (Double/isFinite (double step-size)))
    (refuse :invalid-integrator address))
  (k/kernel
   iterations
   (fn [t context]
     (hmc/trajectory-step
      t (assoc context :address address :step-size step-size :steps steps)
      (fn [{:keys [value]}]
        (when (or (:until context) (:trace/pending t) (:trace/error t)
                  (seq (get-in context [:policy-options :interventions]))
                  (contains? (:constraints context) address)
                  (contains? (get-in context [:policy-options :constraints]) address))
          (refuse :unsupported-context address))
        (let [{:keys [value+grad]} (bind-force t)]
          [[value] (fn [q] (vec (second (value+grad (double-array q))))) first]))))
   (assoc (select-keys opts [:burn :samples]) :id ::partial-hmc)))
