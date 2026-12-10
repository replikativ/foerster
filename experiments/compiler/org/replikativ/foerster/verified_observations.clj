(ns org.replikativ.foerster.verified-observations
  "Experiment with Beichte-checked likelihood regions in a Spindel slice."
  (:require [beichte.core :as b]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.effects :as effects]
            [org.replikativ.foerster.runtime.observation :as observations]
            [org.replikativ.foerster.runtime.region :as region]
            [org.replikativ.foerster.tracked :as tracked]
            [org.replikativ.spindel.core :as sp]
            [org.replikativ.spindel.savepoint :as savepoint]))

(def ^:private operations
  (into {} (map (juxt identity var-get))
        [#'dist/normal #'dist/flip #'clojure.core/+ #'clojure.core/- #'clojure.core/*
         #'clojure.core/inc #'clojure.core/dec #'clojure.core/< #'clojure.core/=
         #'clojure.core/count #'clojure.core/nth #'clojure.core/into #'clojure.core/quot #'clojure.core/>]))

(defn- site-vars [name]
  (cond-> #{(ns-resolve 'org.replikativ.foerster.effects name)}
    (find-ns 'org.replikativ.foerster.core)
    (conj (ns-resolve 'org.replikativ.foerster.core name))))

(defn ^:no-doc standard-roots [vars]
  (mapv operations vars))

(defn ^:no-doc region-enabled? [world]
  (and (observations/inline-ready? world)
       (nil? (tracked/ledger world))
       (savepoint/handled? world :inference/choose)))

(defn- refuse [form]
  (throw (ex-info "Expression outside the verified region subset" {:form form})))

(defn- symbol-for [v]
  (symbol (str (.ns ^clojure.lang.Var v)) (str (.sym ^clojure.lang.Var v))))

(defn- lower-bindings [bindings scope lower]
  (when-not (and (vector? bindings) (even? (count bindings))) (refuse bindings))
  (reduce (fn [[out scope] [local value]]
            (when-not (and (simple-symbol? local) (not= '& local)) (refuse local))
            [(conj out local (lower value scope)) (assoc scope local :value)])
          [[] scope] (partition 2 bindings)))

(defn- preserved [form symbol args]
  (with-meta (cons symbol args) (meta form)))

(defn- compile-region [ns inputs body emitter proof?]
  (let [references (volatile! {})
        captures (volatile! #{})
        sample-vars (site-vars 'sample)
        observe-vars (site-vars 'observe)
        lower
        (fn lower [form scope]
          (cond
            (symbol? form) (case (get scope form)
                             :value form
                             :input (do (vswap! captures conj form) form)
                             (refuse form))
            (vector? form) (mapv #(lower % scope) form)
            (seq? form)
            (let [[head & args] form
                  v (when (and (symbol? head) (not (contains? scope head)))
                      (ns-resolve ns head))]
              (cond
                (#{#'clojure.core/let #'clojure.core/loop} v)
                (let [[bindings & body] args
                      [bindings scope] (lower-bindings bindings scope lower)]
                  (list* (symbol "clojure.core" (name head)) bindings
                         (mapv #(lower % scope) body)))

                (= v #'clojure.core/letfn)
                (let [[fns & body] args
                      names (mapv first fns)]
                  (when-not (and (vector? fns) (every? simple-symbol? names)
                                 (= (count names) (count (set names))))
                    (refuse form))
                  (let [scope (into scope (map #(vector % :task-function)) names)
                        fns (mapv (fn [[name params & body :as definition]]
                                    (when-not (and (vector? params) (every? simple-symbol? params)
                                                   (not-any? #{'&} params))
                                      (refuse definition))
                                    (let [[[task & forms]] body
                                          locals (into scope (map (fn [p] [p :value])) params)]
                                      (when-not (and (= 1 (count body)) (symbol? task)
                                                     (not (contains? locals task))
                                                     (= #'sp/task (ns-resolve ns task)))
                                        (refuse definition))
                                      (list* name params (mapv #(lower % locals) forms))))
                                  fns)]
                    (list* 'clojure.core/letfn fns (mapv #(lower % scope) body))))

                (= #'sp/await v)
                (let [[call] args]
                  (when-not (and (= 1 (count args)) (seq? call)
                                 (= :task-function (get scope (first call))))
                    (refuse form))
                  (preserved call (first call) (mapv #(lower % scope) (rest call))))

                (#{'do 'if 'recur} head)
                (list* head (mapv #(lower % scope) args))

                (contains? operations v)
                (let [target (if proof?
                               (symbol-for v)
                               (or (get @references v)
                                   (let [local (gensym (str (name (symbol-for v)) "__"))]
                                     (vswap! references assoc v local)
                                     local)))]
                  (preserved form target (mapv #(lower % scope) args)))

                (or (contains? observe-vars v) (contains? sample-vars v))
                (let [observed? (contains? observe-vars v)
                      [law value option id] (if observed? args [(first args) nil (second args) (nth args 2 nil)])
                      {:keys [line column]} (meta form)]
                  (when-not (and (= (if observed? 4 3) (count args)) (= :id option))
                    (refuse form))
                  (if proof?
                    (preserved form (symbol-for v) (mapv #(lower % scope) args))
                    (list emitter (bit-and 0x3fffffff (hash [(str ns) line column]))
                          observed? (lower law scope) (lower value scope) (lower id scope))))

                :else (refuse form)))

            (region/immutable-value? form) form
            :else (refuse form)))]
    (let [form (lower body (zipmap inputs (repeat :input)))]
      [form @references (vec (sort @captures))])))

(defn- verify [ns inputs body emitter]
  (try
    (let [[form references captures] (compile-region ns inputs body emitter false)
          registry (merge (b/default-registry)
                          (zipmap (keys operations) (repeat :pure))
                          (zipmap (site-vars 'observe) (repeat {:effect :pure :flags #{::observe}}))
                          (zipmap (site-vars 'sample) (repeat {:effect :pure :flags #{::sample}})))
          ;; The lowerer accepts only immediate awaits of local task functions.
          ;; Check their bodies and calls together after removing those wrappers.
          source (first (compile-region ns inputs body emitter true))
          descriptor (b/analyze-full source {:registry registry :source-resolver nil
                                             :ns (str ns) :locals (set inputs)})]
      (when (and (= :pure (:effect descriptor))
                 (every? #{::observe ::sample} (:flags descriptor)))
        [form references captures (:flags descriptor)]))
    (catch Exception _ nil)))

(sp/defeffect begin-choices [_ ctx]
  (savepoint/publish-op region/entry-site nil (savepoint/address nil ctx)))

(sp/defeffect run-choices [[build expected actual terminal] ctx]
  (let [world (sp/current-world)
        address (if (seq (:path ctx)) #(savepoint/address % ctx) identity)]
    [:value (if (and (region-enabled? world)
                     (every? true? (map identical? expected actual)))
              (region/execute!
               world
               (fn [decide]
                 (build (fn [site observed? law value id]
                          (when (nil? id)
                            (throw (ex-info "The region needs an explicit choice ID" {})))
                          (decide (address id)
                                  {:site site :dist law :value value :observed? observed? :options {}}))
                        actual))
               terminal)
              (region/discard! world))]))

(defn ^:no-doc choices-enabled? [inputs expected actual]
  (let [world (sp/current-world)]
    (and (region-enabled? world) (region/permitted? world) (savepoint/seed world)
         (every? true? (map identical? expected actual))
         (every? region/immutable-value? inputs))))

(defn- emit-choices [fallback emitter [form references captures] token]
  (let [vars (vec (keys references))
        ops (mapv symbol-for vars)
        expected-vars (mapv #(list 'var %) ops)
        terminal `{:token ~token
                   :live? (fn []
                            (every? true? (map identical? (standard-roots ~expected-vars) [~@ops])))}]
    `(let [expected# (standard-roots ~expected-vars)
           result# (if (choices-enabled? [~@captures] expected# [~@ops])
                     (do (begin-choices)
                         (run-choices (fn [~emitter [~@(map references vars)]] ~form) expected# [~@ops]
                                      ~terminal))
                     nil)]
       (if result# (nth result# 0) ~fallback))))

(defn ^:no-doc compile-terminal [ns inputs forms token]
  (when (seq forms)
    (let [body (cons 'do forms)
          emitter (gensym "record__")
          [_ _ _ flags :as proof] (verify ns inputs body emitter)]
      (cond
        (contains? flags ::sample) [(emit-choices body emitter proof token)]

        (next forms)
        (when-let [tail (compile-terminal ns inputs (next forms) token)]
          (cons (first forms) tail))

        :else
        (let [[op bindings & body] (when (seq? (first forms)) (first forms))]
          (when (and (#{'let 'clojure.core/let} op)
                     (not (some #{op} inputs))
                     (identical? #'clojure.core/let (ns-resolve ns op))
                     (vector? bindings) (even? (count bindings))
                     (seq bindings) (every? simple-symbol? (take-nth 2 bindings)))
            (let [[local value] bindings
                  remainder (subvec bindings 2)
                  tail (compile-terminal ns (conj (set inputs) local)
                                         (if (seq remainder) [(list* op remainder body)] body) token)]
              (when tail [(with-meta (list* op [local value] tail) (meta (first forms)))]))))))))
