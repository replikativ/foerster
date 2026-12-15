(ns org.replikativ.foerster.ordered.conjugacy
  "One symbolic latent, closed data, and a direct return of the latent.
  Each rule supplies the posterior state and recognizes a likelihood.
  Existing Foerster conjugate updates do the statistical work."
  (:require [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.model.conjugate :as conjugate]
            [org.replikativ.foerster.ordered.interpreter :as interpreter]))

(defn- decline [reason]
  (throw (ex-info "Outside the conjugate target" {:reason reason})))

(defn- finite! [x]
  (if (and (number? x) (Double/isFinite (double x))) x (decline :numerical-range)))

(defn- beta-score [prior posterior _]
  ;; Precompute normalization once. Keep the original prior constant for
  ;; the joint, independently of the marginal evidence calculation.
  (let [log-beta (finite! (dist/lbeta (:alpha prior) (:beta prior)))
        a (dec (:alpha posterior))
        b (dec (:beta posterior))]
    (fn [x]
      (when-not (< 0.0 x 1.0) (decline :outside-interior))
      (- (+ (* a (Math/log x)) (* b (Math/log1p (- x)))) log-beta))))

(defn- log-bernoulli [{:keys [alpha beta]} y]
  (when-not (and (number? y) (or (== 0 y) (== 1 y))) (decline :outside-support))
  ;; Avoid subtracting two potentially large log-beta values.
  (let [[hit miss] (if (== 1 y) [alpha beta] [beta alpha])]
    (when (= hit (inc hit)) (decline :numerical-range))
    (- (Math/log1p (/ miss hit)))))

(def ^:private rules
  {org.replikativ.foerster.dist.Beta
   {:init (fn [prior _] (conjugate/beta-bernoulli (:alpha prior) (:beta prior)))
    :family :beta-bernoulli
    :likelihood 'org.replikativ.foerster.dist/bernoulli
    :condition (fn [args] (when (seq args) (decline :arity)) {})
    :log-predictive log-bernoulli
    :score beta-score}
   org.replikativ.foerster.dist.Normal
   {:init (fn [prior params] (conjugate/normal-mean (:mu prior) (:sigma prior) (:obs-sd params)))
    :family :normal-mean
    :likelihood 'org.replikativ.foerster.dist/normal
    :condition (fn [args]
                 (when-not (= 1 (count args)) (decline :arity))
                 ;; Validate the fixed scale at construction, before the value.
                 {:obs-sd (:sigma (dist/normal 0 (first args)))})
    :log-predictive #(dist/logpdf (conjugate/predictive %1) (finite! %2))
    :score (fn [_ posterior evidence] (fn [x] (+ evidence (dist/logpdf posterior x))))}})

(defrecord ^:private Conditional [parameters])

(defrecord ^:private DeferredVector [items])

(defn reduction-context
  "One evaluation owns one delayed choice. Its prior may depend on retained
  values. A conditional law captures its scale, never a stale posterior."
  []
  (let [latent (Object.)
        state (volatile! nil)
        symbolic? #(or (identical? latent %) (instance? Conditional %) (instance? DeferredVector %))
        ground (fn [x] (when (symbolic? x) (decline :parameter-escape)) x)]
    (letfn [(restore [v x]
              (cond
                (identical? latent v) x
                (instance? DeferredVector v) (mapv #(restore % x) (:items v))
                :else (ground v)))
            (law [q args]
              (let [{:keys [likelihood condition]} (:rule @state)]
                (if (and (= q likelihood) (identical? latent (first args)))
                  (->Conditional (condition (mapv ground (rest args))))
                  (apply (find-var q) (mapv ground args)))))
            (start! [prior address]
              (let [rule (rules (class prior))]
                (when (or @state (nil? rule)) (decline :unsupported-prior))
                (vreset! state {:prior prior :address address :rule rule})
                latent))
            (predict! [conditional value]
              (when-not (instance? Conditional conditional) (decline :unsupported-likelihood))
              (let [{:keys [prior rule posterior]} @state
                    params (:parameters conditional)
                    current (if posterior (merge posterior params) ((:init rule) prior params))
                    weight (finite! ((:log-predictive rule) current value))]
                (vswap! state assoc :posterior (conjugate/update current value))
                weight))
            (finish []
              (when-not @state (decline :missing-latent))
              (let [{:keys [prior rule posterior address]} @state]
                {:family (:family rule) :address address :prior prior
                 :posterior (if posterior (conjugate/posterior posterior) prior)}))]
      {:ground ground :law law :start! start! :predict! predict! :finish finish
       :latent latent :conditional? #(instance? Conditional %)
       :pack (fn [xs]
               (when (some #(instance? Conditional %) xs) (decline :parameter-escape))
               (if (some symbolic? xs) (->DeferredVector xs) xs))
       :restore restore})))

(defn target
  "Full elimination for models returning only the single parameter.
  Preserve the mathematical joint and evidence, not trace diagnostics."
  [program inputs]
  (when (:dialect program) (decline :expected-model))
  (let [{:keys [latent start! predict! finish] :as ctx} (reduction-context)
        seen (volatile! #{})
        log-evidence (volatile! 0.0)
        site (fn [{:keys [kind law value address]}]
               (case kind
                 :sample (start! law address)
                 :observe (do (vswap! seen conj address)
                              (vswap! log-evidence + (predict! law value))
                              value)
                 :factor (decline :extra-factor)))
        result (interpreter/execute program inputs (assoc ctx :site site))]
    (when-not (identical? latent result) (decline :unsupported-result))
    (let [{:keys [prior posterior] :as summary} (finish)
          score (:score (rules (class prior)))
          evidence (finite! @log-evidence)]
      (assoc (dissoc summary :prior) :observations @seen
             :log-evidence evidence :log-joint (score prior posterior evidence)))))
