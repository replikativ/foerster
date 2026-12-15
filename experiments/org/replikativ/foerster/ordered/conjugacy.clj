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

(defn target
  "Derive a posterior law for direct sampling, normalized evidence, and a
  constant-work joint on natural coordinates. These preserve mathematical
  targets, not rounding, intermediate sites, draws or pointwise diagnostics.
  Interpretation performs no draws. Any concrete demand for the latent or
  its symbolic law outside the recognized uses rejects the transformation."
  [program inputs]
  (let [latent (Object.)
        prior (volatile! nil)
        state (volatile! nil)
        address (volatile! nil)
        seen (volatile! #{})
        log-evidence (volatile! 0.0)
        ground (fn [x]
                 (when (or (identical? x latent) (instance? Conditional x))
                   (decline :parameter-escape))
                 x)
        law (fn [q args]
              (let [{:keys [likelihood condition]} (rules (class @prior))]
                (if (and (= q likelihood) (identical? latent (first args)))
                  (->Conditional (condition (mapv ground (rest args))))
                  (apply (find-var q) (mapv ground args)))))
        site (fn [{:keys [kind law value] id :address}]
               (case kind
                 :sample
                 (do (when (or @prior (nil? (rules (class law)))) (decline :unsupported-prior))
                     (vreset! address id)
                     (vreset! prior law)
                     latent)
                 :observe
                 (do (when-not (instance? Conditional law) (decline :unsupported-likelihood))
                     (let [{:keys [init log-predictive]} (rules (class @prior))
                           params (:parameters law)
                           current (if @state (merge @state params) (init @prior params))]
                       (vswap! seen conj id)
                       (vswap! log-evidence + (finite! (log-predictive current value)))
                       (vreset! state (conjugate/update current value)))
                     value)
                 :factor (decline :extra-factor)))
        result (interpreter/execute program inputs {:ground ground :law law :site site})]
    (when-not (identical? latent result) (decline :unsupported-result))
    (let [posterior (if @state (conjugate/posterior @state) @prior)
          {:keys [family score]} (rules (class @prior))
          evidence (finite! @log-evidence)]
      {:family family :address @address :observations @seen :posterior posterior
       :log-evidence evidence :log-joint (score @prior posterior evidence)})))
