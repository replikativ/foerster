(ns org.replikativ.foerster.ordered.anf
  "Normalize the resolved definition without evaluating user expressions.
  Blocks own ordered bindings. Branches share only dominating values."
  (:require [org.replikativ.spindel.compiler.control :as control]
            [org.replikativ.foerster.analysis :as analysis]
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

(defn- instruction [op data args operand]
  (case op
    :effect (reject :effect-boundary data)
    :site (let [[law options] args]
            (lower-site data (operand law) (mapv operand options)))
    :constructor (do (check-operation! :law data args) [:law data (mapv operand args)])
    :math (do (when-not (math/operation data (count args)) (reject :unsupported-call data))
              [:call data (mapv operand args)])
    :call (let [q (first data)]
            (when-not (core-operation? q) (reject :unsupported-call q))
            [:call q (mapv operand args)])))

(defn normalizer [external]
  (let [lower (control/normalizer external instruction)]
    (fn [env program]
      (lang/check! lang/ModelCore program)
      (lower env program))))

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

(defn- operands [[op x y :as instr]]
  (case op
    (:law :call) (do (check-operation! op x y) y)
    :lookup [x]
    (:sample :observe :factor :logpdf :integrate) (drop 2 instr)))

(defn verify! [{:keys [body dialect eliminate] :as program}]
  (lang/check! (case dialect nil lang/ModelANF :score lang/ScoreANF) body)
  (control/verify! program operands
                   (when (= :score dialect)
                     (fn [steps root?] (verify-score-steps! steps (when root? eliminate))))))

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
