(ns org.replikativ.foerster.ordered.plan
  "Definition-level analysis for ordered inference. Structure is shared
  across consumers. No world state or machine code here."
  (:require [org.replikativ.spindel.compiler.control :as control]
            [org.replikativ.foerster.analysis :as analysis]
            [org.replikativ.foerster.ordered.anf :as anf]
            [org.replikativ.foerster.ordered.score :as score]
            [org.replikativ.foerster.runtime.region :as region]))

(defn- summarize
  "Index dominating samples before score lowering changes their binders.
  Control and unsupported sites split proposal groups, even within one block."
  [{[_ steps [_ result]] :body :as model}]
  (let [defs (into {} (map (fn [[_ id op]] [[:use id] op])) steps)
        [op args] (defs result)
        events (keep (fn [[_ id [op _ law addr]]]
                       (case op
                         (:loop :branch) :fence
                         :sample (let [[kind ctor params] (defs law)
                                       address (when (and (= :lit (first addr)) (keyword? (second addr))) (second addr))]
                                   {:id id :address address
                                    :ctor (when (= kind :law) ctor)
                                    :params (when (= kind :law) params)
                                    :real? (and (some? address) (= kind :law)
                                                (= :real (analysis/support (symbol (name ctor)))))})
                         nil)) steps)
        samples (filterv map? events)]
    (cond-> {:kind :candidate :model model :score (delay (score/lower model))
             :samples samples
             :returns-samples? (and (= :vector op) (= args (mapv #(vector :use (:id %)) samples)))
             :groups (into [] (keep (fn [run]
                                      (when (and (:real? (first run)) (next run)) (mapv :address run))))
                           (partition-by #(boolean (:real? %)) events))}
      (empty? samples) (assoc :kind :ordinary :reason :no-root-sample))))

(defn- finish [result {:keys [steps captures exit]}]
  (if (or (seq steps) (and (empty? result) exit))
    (conj result (summarize (anf/verify! {:params captures :body [:block steps exit]})))
    result))

(defn- recorded-input [[op target args]]
  ;; Recognize an existing effect by resolved Var and fixed address.
  ;; Leave the value expression (possibly an await) entirely to Spindel.
  (when (and (= :effect op)
             (#{'org.replikativ.foerster.effects/deterministic
                'org.replikativ.foerster.core/deterministic} target)
             (= 3 (count args)) (= [:literal :id] (second args))
             (= :literal (first (last args))) (keyword? (second (last args))))
    (second (last args))))

(defn- boundary [binding [op :as expr] {:keys [reason context]}]
  (let [recorded (recorded-input expr)]
    (cond-> {:kind :boundary :op op :reason reason :binding binding}
      (= :effect-boundary reason) (assoc :effect context)
      recorded (assoc :recorded-at recorded))))

(defn definition [model]
  (let [entries (control/partition-program (anf/definition model) anf/normalizer finish boundary)
        counts (frequencies (mapcat #(map :address (:samples %)) entries))
        groups (filterv #(every? (fn [address] (= 1 (counts address))) %) (mapcat :groups entries))
        recorded (into {} (for [{:keys [binding recorded-at]} entries :when (and binding recorded-at)]
                            [(into [:local] binding) recorded-at]))]
    {:entries entries :groups groups :recorded recorded}))

(deftype ^:private Prepared [model args structure])

(defn prepare
  "Prepare once at the inference boundary. All ordered consumers accept
  the result in place of the application for planning only."
  [app]
  (if (instance? Prepared app)
    app
    (if-let [[model args] (analysis/application-parts app)]
      (Prepared. model args (definition model))
      (throw (ex-info "Expected analysis/application" {:reason :opaque-factory})))))

(defn rebind
  "Share only the definition and delayed score programs across datasets."
  [^Prepared prepared app]
  (let [[model args] (analysis/application-parts app)]
    (when-not (identical? model (.-model prepared))
      (throw (ex-info "Different model definition" {:reason :different-model})))
    (Prepared. model args (.-structure prepared))))

(defn parts [app]
  (let [^Prepared p (prepare app)]
    [(.-structure p) (.-args p)]))

(defn whole
  "Require uninterrupted coverage including the result. No filtering of
  ordinary entries or fences is permitted before this check."
  [app]
  (let [[{:keys [entries]} args] (parts app)
        [entry] entries]
    (when-not (and (= 1 (count entries)) (:model entry))
      (throw (ex-info "Incomplete definition" {:reason :incomplete-definition})))
    (when-not (every? region/inert? args)
      (throw (ex-info "Opaque application input" {:reason :opaque-input})))
    [entry (mapv (fn [[kind i]]
                   (when-not (= :arg kind)
                     (throw (ex-info "Unexpected external capture" {:reason :external-input})))
                   (args i))
                 (:params (:model entry)))]))

(defn explain
  "Structural evidence only. Does not specialize data or force score lowering."
  [app]
  (let [[{:keys [entries groups]}] (parts app)]
    {:groups groups
     :entries (mapv (fn [{:keys [samples] :as entry}]
                      (cond-> (select-keys entry [:kind :op :reason :recorded-at :returns-samples?])
                        samples (assoc :samples (mapv #(select-keys % [:address :ctor :real?]) samples))))
                    entries)}))
