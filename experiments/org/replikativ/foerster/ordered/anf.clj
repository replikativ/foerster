(ns org.replikativ.foerster.ordered.anf
  "Normalize the resolved definition without evaluating user expressions.
  Blocks own ordered bindings. Branches share only dominating values."
  (:require [org.replikativ.foerster.analysis :as analysis]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.ordered.language :as lang]
            [org.replikativ.foerster.ordered.math :as math]))

(defn- reject [reason context]
  (throw (ex-info "Unsupported or invalid ordered program"
                  {:reason reason :context context})))

(defn- lower-site [{:keys [kind valid? positions loc]} law args]
  ;; The caller has already lowered law and ALL option values left to right.
  (let [source {:loc loc}
        id (get args (:id positions))]
    (when-not (and valid? (if (= kind :factor) (empty? positions) id))
      (reject :site-options source))
    (case kind
      :latent [:sample source law id]
      :observed [:observe source law id (get args (:observe positions))]
      :factor [:factor source law])))

(defn- core-operation? [q]
  (and (analysis/pure-fns q)
       (or (= "clojure.core" (namespace q)) (= q 'org.replikativ.foerster.dist/lgamma))))

(defn- check-operation! [op q args]
  (case op
    :call (when-not (or (core-operation? q) (math/operation q (count args)))
            (reject :unsupported-call q))
    :law (when-not (and (= "org.replikativ.foerster.dist" (namespace q))
                        (::dist/constructor (meta (find-var q))))
           (reject :unsupported-law q))))

(defn normalizer
  "Lower one or more resolved expressions in a shared SSA name supply.
  External references are resolved by the caller, never from source names."
  [external]
  (let [counter (volatile! -1)
        fresh #(vswap! counter inc)]
    (letfn [(block [env expr]
              (let [steps (volatile! [])
                    emit (fn [op]
                           (let [id (fresh)]
                             (vswap! steps conj [:bind id op])
                             [:use id]))
                    v (lower env emit expr)]
                [:block @steps (if (= :again (first v)) v [:return v])]))
            (lower [env emit [op data args]]
              (let [operand (fn [x]
                              (let [a (lower env emit x)]
                                (when (= :again (first a)) (reject :non-tail-recur x))
                                a))]
                (case op
                  :literal [:lit data]
                  :ref (or (env data) (external data))
                  :do (if (seq args)
                        (do (doseq [x (butlast args)] (operand x))
                            (lower env emit (peek args)))
                        [:lit nil])
                  (:let :loop)
                  (let [bound (reduce (fn [e [id _ init]]
                                        (assoc e id (lower e emit init))) env data)]
                    (if (= op :let)
                      (lower bound emit args)
                      ;; Initializers see preceding initializers. Body parameters
                      ;; are fresh definitions, reassigned simultaneously on recur.
                      (let [ids (mapv first data)
                            slots (mapv (fn [id] [(fresh) (bound id)]) ids)
                            locals (zipmap ids (map (fn [[n]] [:use n]) slots))]
                        (emit [:loop slots (block (merge env locals) args)]))))
                  :recur [:again (mapv operand args)]
                  :if (let [[t yes no] args]
                        (emit [:branch (operand t) (block env yes) (block env no)]))
                  :site (let [[law options] args]
                          (emit (lower-site data (operand law) (mapv operand options))))
                  :constructor (do (check-operation! :law data args) (emit [:law data (mapv operand args)]))
                  :math (do (when-not (math/operation data (count args)) (reject :unsupported-call data))
                            (emit [:call data (mapv operand args)]))
                  :call (let [q (first data)]
                          (when-not (core-operation? q) (reject :unsupported-call q))
                          (emit [:call q (mapv operand args)]))
                  :vector (emit [:vector (mapv operand args)]))))]
      (fn [env program]
        (lang/check! lang/ModelCore program)
        (block env program)))))

(defn- verify-score-steps!
  "Every supplied choice is scored once, at the read. A score-only
  program can have one unconditional integration point."
  [steps eliminate]
  (loop [[[_ id [op source _ address] :as step] & more] steps pending eliminate]
    (if-not step
      (when pending (reject :missing-integration pending))
      (case op
        :lookup
        (let [[_ _ [next-op info _ addr value]] (first more)]
          (when-not (and (= :logpdf next-op) (= :sample (:kind info))
                         (= addr source) (= value [:use id]))
            (reject :unscored-lookup id))
          (recur (next more) pending))
        :integrate
        (do (when-not (and pending (= [:lit pending] address))
              (reject :unexpected-integration id))
            (recur more nil))
        (do (when (and (= :logpdf op) (not= :observe (:kind source)))
              (reject :unpaired-score id))
            (recur more pending))))))

(defn verify!
  "Check unique definitions, dominance, primitive vocabulary and loop exits.
  Each branch gets a copy of the incoming scope. Only the final, returned
  branch in a loop body may transfer control to its enclosing loop."
  [{:keys [params body dialect] :as program}]
  (lang/check! (case dialect nil lang/ModelANF :score lang/ScoreANF) body)
  (let [seen (volatile! #{})]
    (letfn [(define [scope id]
              (when (@seen id) (reject :duplicate-definition id))
              (vswap! seen conj id)
              (conj scope id))
            (check [scope [op id]]
              (case op
                :use (when-not (scope id) (reject :unbound id))
                :arg (when (>= id (count params)) (reject :missing-parameter id))
                :lit nil))
            (verify [scope [_ steps [exit result]] arity eliminate]
              (when (= :score dialect)
                (verify-score-steps! steps eliminate))
              (let [scope
                    (reduce
                     (fn [scope [_ id [op x y z :as instr]]]
                       (case op
                         (:law :call) (do (check-operation! op x y)
                                          (doseq [a y] (check scope a)))
                         :vector (doseq [a x] (check scope a))
                         :lookup (check scope x)
                         (:sample :observe :factor :logpdf :integrate) (doseq [a (drop 2 instr)] (check scope a))
                         :branch (let [tail (and (= :return exit) (= [:use id] result)
                                                 (= id (second (peek steps))))]
                                   (check scope x)
                                   (doseq [arm [y z]] (verify scope arm (when tail arity) nil)))
                         :loop (do (doseq [[_ init] x] (check scope init))
                                   (verify (reduce define scope (map first x)) y (count x) nil)))
                       (define scope id))
                     scope steps)]
                (case exit
                  :return (check scope result)
                  :again (do (when-not (= arity (count result))
                               (reject :invalid-recur {:expected arity :actual (count result)}))
                             (doseq [a result] (check scope a))))))]
      (verify #{} body nil (:eliminate program))
      (assoc program :next-id (inc (reduce max -1 @seen))))))

(defn definition
  "Resolved source for a closed, fixed-arity analysis/model."
  [model]
  (try
    (select-keys (analysis/closed-definition model) [:params :program])
    (catch clojure.lang.ExceptionInfo e
      (if (= ::analysis/trace-required (:type (ex-data e)))
        (reject :unsupported-definition (:reason (ex-data e)))
        (throw e)))))

(defn prepare
  "A shadow compiler for closed, fixed-arity analysis/model definitions."
  [model]
  (let [{:keys [params program]} (definition model)
        normalize (normalizer #(reject :unbound %))
        env (zipmap params (mapv (fn [i] [:arg i]) (range (count params))))]
    (verify! {:params params :body (normalize env program)})))
