(ns org.replikativ.foerster.runtime.choice
  "Pointwise scoring and latent decisions for inference executors."
  (:require [org.replikativ.foerster.dist :as dist]))

(def ^:private library-logpdf dist/logpdf)

(defn standard-scoring? []
  ;; A replaced scorer may have effects. Only ordinary publication may call it.
  (identical? library-logpdf dist/logpdf))

#?(:clj
   (defn prepare-observation
     "One fixed observation. Publish an immutable scorer on first use,
     or false for ordinary scoring. A changed law class or a replaced
     logpdf always takes the ordinary path."
     [value]
     (let [cache (java.util.concurrent.atomic.AtomicReference.)]
       (fn [law]
         (let [cached (.get cache)]
           (cond
             (false? cached) (dist/logpdf law value)
             (not (standard-scoring?)) (dist/logpdf law value)
             cached (cached law)
             :else
             (let [prepared (when law (dist/-prepare-observation law value))
                   cls (class law)
                   score (if prepared
                           (fn [d] (if (identical? cls (class d))
                                     (prepared d)
                                     (dist/logpdf d value)))
                           false)]
               (.compareAndSet cache nil score)
               (if score (score law) (dist/logpdf law value)))))))))

(defn observed [law value temperature]
  (let [score (dist/logpdf law value)
        target (cond (nil? temperature) score
                     (zero? temperature) 0.0
                     :else (* temperature score))]
    {:value value :note {:dist law :log-prob target :log-lik score :observed? true}}))

(defn- finite-score? [x]
  (and (number? x) #?(:clj (Double/isFinite (double x)) :cljs (js/isFinite x))))

(defn latent
  "Decide a latent choice. The caller supplies any proposal decision and
  the draw function. A returned :weight is the contribution to a weighted run."
  [law address {:keys [init proposal]} {:keys [keep? init? out-of-support]} old drawn draw!]
  (let [old-note (:note old)
        old-value (:value old)
        ;; a law with no density keeps a value only when it is the same law
        kept-score (when (and (not drawn) keep? old (not (:observed? old-note))
                              (dist/same-law? law (:dist old-note)))
                     (dist/logpdf law old-value))]
    (cond
      (and (some? kept-score) (:constrained? old-note) (not (:intervened? old-note)))
      {:value old-value :note {:dist law :log-prob kept-score :constrained? true}
       :weight kept-score}

      (and (some? kept-score) (= :keep out-of-support) (not (finite-score? kept-score)))
      {:value old-value :note {:dist law :log-prob kept-score :kept? true :out-of-support? true}}

      drawn
      (let [{:keys [value log-proposal symmetric? reverse-log-proposal]} drawn
            _ (when-not (or symmetric? (number? log-proposal))
                (throw (ex-info "A proposal returns :log-proposal or :symmetric? true"
                                {:type :org.replikativ.foerster.runtime.trace/malformed-proposal
                                 :address address :proposal (dissoc drawn :value)})))
            score (dist/logpdf law value)]
        (cond-> {:value value
                 :note (cond-> {:dist law :log-prob score :log-proposal log-proposal :moved? true}
                         symmetric? (assoc :symmetric? true)
                         reverse-log-proposal (assoc :reverse-log-proposal reverse-log-proposal))}
          (not symmetric?) (assoc :weight (- score log-proposal))))

      (finite-score? kept-score)
      {:value old-value :note {:dist law :log-prob kept-score :kept? true}}

      :else
      (let [initial (when init? init)
            value (if (some? initial) initial (draw! (or proposal law)))
            score (dist/logpdf law value)
            proposal-score (cond (some? initial) score
                                 proposal (dist/logpdf proposal value)
                                 :else (or (dist/-draw-logpdf law value) score))]
        (cond-> {:value value
                 :note (cond-> {:dist law :log-prob score :log-proposal proposal-score}
                         (and keep? old) (assoc :redrawn? true))}
          (not= score proposal-score) (assoc :weight (- score proposal-score)))))))

(defn forced [options address]
  (when-let [entry (find (::forced options) address)]
    {:value (val entry) :symmetric? true}))

(defn plain
  "The pointwise decision for an ordinary observation or sample. A driver
  supplies any proposal decision and the source of a fresh draw."
  [law address observed? value site-options options old drawn draw!]
  (cond
    observed?
    (let [decision (observed law value (:temperature options))]
      (assoc decision :weight (get-in decision [:note :log-prob])))

    (contains? (:constraints options) address)
    (let [value (get (:constraints options) address)
          score (dist/logpdf law value)]
      {:value value :note {:dist law :log-prob score :constrained? true} :weight score})

    :else (latent law address site-options options old drawn draw!)))
