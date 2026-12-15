(ns org.replikativ.foerster.inference.planning
  "Match algorithm requirements to a model implementation at the inference
  boundary. Explanation never probes a task factory. Only execution of an
  explicitly forced legacy factory can use the compatibility probe."
  (:require [clojure.set :as set]
            [org.replikativ.foerster.block :as block]
            [org.replikativ.foerster.analysis :as analysis]
            [org.replikativ.foerster.inference.compiled :as compiled]))

(defn- execution [{:keys [compiled?] :as opts}]
  (when (and (contains? opts :compiled?) (contains? opts :execution))
    (throw (ex-info "Choose either :execution or :compiled?" {:type ::conflicting-options})))
  (let [mode (if (contains? opts :compiled?) (if compiled? :compiled :trace) (:execution opts :auto))]
    (when-not (#{:auto :trace :compiled} mode)
      (throw (ex-info "Expected :auto, :compiled or :trace" {:type ::invalid-execution :execution mode})))
    mode))

(defn- requirements [method opts forced?]
  (case method
    :rmh (cond
           (:pointwise? opts) #{:draw :result :score!}
           (or forced? (false? (:pointwise? opts))) #{:draw :result :log-density}
           :else #{:draw :result :log-density :diagnostics})
    :tempered #{:draw :result :score! :real-line}
    (throw (ex-info "No execution planner for method" {:type ::unknown-method :method method}))))

(defn- inspect [factory]
  (if-let [[model args] (analysis/application-parts factory)]
    (try
      (let [g (compiled/automatic-graph model args)
            checked (compiled/prepare-graph model args g)]
        (if (:reasons checked) checked (merge checked (compiled/describe g))))
      (catch clojure.lang.ExceptionInfo e
        (if (= ::analysis/trace-required (:type (ex-data e)))
          {:reasons [{:reason (:reason (ex-data e))}]}
          (throw e))))
    {:reasons [{:reason :opaque-factory}]}))

(defn- select-backend [factory method opts]
  (let [mode (execution opts)
        forced? (= mode :compiled)
        needs (requirements method opts forced?)
        population? (and (= method :tempered) (contains? opts :proposal))
        trace (fn [reason]
                {:backend (if population? :unsupported :trace) :reasons [{:reason reason}]})]
    (cond
      (and population? (not (#{:independent :random-walk} (:proposal opts))))
      (trace :unknown-proposal)
      (= mode :trace) (trace :requested)
      forced? {:backend :compiled :requested? true :requires needs}
      (or (not= :fresh (:world-policy opts :fresh)) (contains? opts :world-opts)) (trace :world-required)
      (:kernel opts) (trace :trace-kernel)
      ;; The default is a trace sweep. Never substitute a joint Gaussian
      ;; population move, even when a model happens to be static.
      (and (= method :tempered) (not population?)) (trace :trace-sweep)
      :else
      (let [{:keys [provides reasons] :as model} (inspect factory)
            missing (when provides (set/difference needs provides))]
        (cond-> (assoc model :requires needs
                       :backend (if (or (seq reasons) (seq missing))
                                  (if population? :unsupported :trace)
                                  :compiled))
          (seq missing) (assoc :reasons [{:reason :missing-capabilities :missing missing}]))))))

(defn explain [factory {:keys [method] :as opts}]
  (dissoc (select-backend factory method opts) ::compiled/emit))

(defn plan [factory method opts]
  (let [decision (select-backend factory method opts)]
    (when (= :unsupported (:backend decision))
      (throw (ex-info "The requested population proposal needs an eligible numeric model"
                      (assoc (dissoc decision ::compiled/emit) :type ::unsupported-proposal :proposal (:proposal opts)))))
    (cond-> decision (:requested? decision) (assoc ::factory factory))))

(defn materialize
  "Build one instance of the chosen executable map. Only the resulting
  numeric functions and their layout reach the sampling loop."
  [{:keys [requires] :as plan}]
  (let [mode (cond (requires :score!) :pointwise
                   (requires :diagnostics) :deferred
                   :else :model)]
    (if-let [emit (::compiled/emit plan)]
      (emit mode)
      (let [factory (::factory plan)
            [model args] (or (analysis/application-parts factory)
                             (when (:requested? plan) (analysis/applied factory))
                             (throw (ex-info "Expected an analysis/model application"
                                             {:type :org.replikativ.foerster.core/not-an-analysis-model})))]
        (apply (if (= mode :pointwise) compiled/compile-pointwise compiled/compile-model) model args)))))

(defn conditional-block
  "Compile a complete conditional once as an ordinary Foerster block.
  The model's first parameter stays symbolic until block-dist supplies its
  input. Remaining arguments specialize the sites and observed data now.
  Latents must be real-line scalars. The block value is the coordinate
  vector in site order, independent of the original model's return value.
  The caller owns the conditional boundary: include all factors affected by
  these coordinates and never score the same observations outside it."
  [id model & data]
  (let [g (compiled/automatic-graph model data 1)
        {:keys [reasons] emit ::compiled/emit} (compiled/prepare-graph model data g)
        {:keys [provides]} (compiled/describe g)]
    (when (or (seq reasons) (not (contains? provides :real-line)))
      (throw (ex-info "A conditional block needs fixed sites and real-line latents"
                      {:type ::unsupported-conditional
                       :refusals (if (seq reasons) reasons [{:reason :real-line-latents-required}])})))
    (let [{:keys [addresses] :as executable} (emit :conditional)]
      (block/block {:block/id id :block/target :complete-conditional
                    :block/latents (mapv (fn [a] {:name a :shape [] :support :real}) addresses)}
                   (select-keys executable [:log-density :sample :sample-log-density :pointwise])))))
