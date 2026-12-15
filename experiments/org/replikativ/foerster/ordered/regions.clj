(ns org.replikativ.foerster.ordered.regions
  "Discover local score programs without running or rewriting a mixed task.
  These are partial scores. Only the original trace owns replay and acceptance."
  (:require [org.replikativ.foerster.analysis :as analysis]
            [org.replikativ.foerster.ordered.anf :as anf]
            [org.replikativ.foerster.ordered.residual :as residual]
            [org.replikativ.foerster.ordered.score :as score]))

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

(defn- finish [result {:keys [steps captures]}]
  (if (seq steps)
    (let [model (anf/verify! {:params captures :body [:block steps [:return [:lit nil]]]})]
      (if (some #(= :sample (first (nth % 2))) steps)
        (conj result {:kind :candidate :score (score/lower model)})
        (conj result {:kind :ordinary :reason :no-root-sample})))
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

(defn discover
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
            (let [[_ steps [_ value]] block]
              (recur (next units)
                     {:steps (into (:steps run) steps)
                      :captures @captures
                      :env (cond-> (:env run) binding (assoc id value))}
                     result))))
        (finish result run)))))

(defn bind
  "Specialize candidates independently. A caller may supply snapshots keyed
  by [:local id name]. Never re-run a prefix to fill in a missing local."
  ([application] (bind application {}))
  ([application snapshots]
   (let [[model args] (or (analysis/application-parts application)
                          (throw (ex-info "Expected analysis/application" {:reason :opaque-factory})))]
     (mapv
      (fn [{:keys [kind score] :as entry}]
        (if (= :candidate kind)
          (let [slots (:params score)
                missing (filterv #(and (= :local (first %)) (not (contains? snapshots %))) slots)]
            (if (seq missing)
              (assoc entry :kind :ordinary :reason :missing-snapshot :missing missing)
              (let [inputs (mapv (fn [[k i :as slot]] (if (= k :arg) (args i) (snapshots slot))) slots)]
                (try
                  (assoc entry :kind :numerical :segments (residual/specialize score inputs 100000))
                  (catch clojure.lang.ExceptionInfo e
                    (assoc entry :kind :ordinary :reason (or (:reason (ex-data e)) :unsupported)))
                  (catch ClassCastException _ (assoc entry :kind :ordinary :reason :operand-type))
                  (catch IllegalArgumentException _ (assoc entry :kind :ordinary :reason :invalid-argument))
                  (catch ArithmeticException _ (assoc entry :kind :ordinary :reason :arithmetic))
                  (catch IndexOutOfBoundsException _ (assoc entry :kind :ordinary :reason :bounds))))))
          entry))
      (discover model)))))
