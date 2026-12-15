(ns org.replikativ.foerster.ordered.plan
  "Definition-level analysis for ordered inference. Structure is shared
  across consumers. No world state or machine code here."
  (:require [org.replikativ.foerster.analysis :as analysis]
            [org.replikativ.foerster.ordered.anf :as anf]
            [org.replikativ.foerster.ordered.score :as score]
            [org.replikativ.foerster.runtime.region :as region]))

(defn- spine
  "Flatten straight-line evaluation only. Branches and loops are indivisible.
  Resolved local IDs are unique across the definition, including shadowing."
  [binding [op data args :as expr]]
  (case op
    :let (concat (mapcat (fn [[id name init]] (spine [id name] init)) data)
                 (spine binding args))
    :do (if (seq args)
          (concat (mapcat #(spine nil %) (pop args)) (spine binding (peek args)))
          [[binding [:literal nil]]])
    [[binding expr]]))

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
  (when (and (= :call op)
             (#{'org.replikativ.foerster.effects/deterministic
                'org.replikativ.foerster.core/deterministic} (first target))
             (= 3 (count args)) (= [:literal :id] (second args))
             (= :literal (first (last args))) (keyword? (second (last args))))
    (second (last args))))

(defn- partition-definition
  "Return ordered candidates and fences. No model invocation or macro expansion.
  Capture descriptors identify parameter slots or previously evaluated locals."
  [model]
  (let [{:keys [params program]} (anf/definition model)
        scope (volatile! (zipmap params (mapv #(vector :arg %) (range (count params)))))
        slots (volatile! {})
        captures (volatile! [])
        external (fn [id]
                   (let [slot (or (@scope id) (throw (ex-info "Unknown external" {:reason :unbound})))]
                     (or (@slots slot)
                         (let [arg [:arg (count @captures)]]
                           (vswap! slots assoc slot arg)
                           (vswap! captures conj slot)
                           arg))))
        lower (anf/normalizer external)
        empty-run {:steps [] :env {} :captures []}]
    (loop [units (seq (spine nil program)) run empty-run result []]
      (if-let [[[id name :as binding] expr] (first units)]
        (let [block (try (lower (:env run) expr)
                         (catch clojure.lang.ExceptionInfo e
                           (if-let [reason (:reason (ex-data e))]
                             {:reason reason}
                             (throw e))))]
          (when binding (vswap! scope assoc id [:local id name]))
          (if-let [reason (:reason block)]
            (let [recorded (recorded-input expr)]
              (vreset! slots {})
              (vreset! captures [])
              (recur (next units) empty-run
                     (conj (finish result run)
                           (cond-> {:kind :boundary :op (first expr) :reason reason :binding binding}
                             recorded (assoc :recorded-at recorded)))))
            (let [[_ steps [_ value :as exit]] block]
              (recur (next units)
                     {:steps (into (:steps run) steps)
                      :captures @captures :exit exit
                      :env (cond-> (:env run) binding (assoc id value))}
                     result))))
        (finish result run)))))

(defn definition [model]
  (let [entries (partition-definition model)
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
