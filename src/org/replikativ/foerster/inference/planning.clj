(ns org.replikativ.foerster.inference.planning
  "Select an implementation of random-walk MH without invoking a factory."
  (:require [org.replikativ.foerster.analysis :as analysis]
            [org.replikativ.foerster.inference.compiled :as compiled]))

(defn- trace-plan [reason]
  {:backend :trace :reasons [{:reason reason}]})

(defn- automatic [factory opts]
  (if (or (not= :fresh (:world-policy opts :fresh)) (contains? opts :world-opts))
    (trace-plan :world-required)
    (if-let [[model args] (analysis/application-parts factory)]
      (try
        (let [g (compiled/automatic-graph model args)
              sites (vals (:sites g))
              dimension (count (filter #(= :latent (:kind %)) sites))
              reasons (compiled/refusals g)]
          (cond
            (seq reasons) {:backend :trace :reasons reasons}
            (zero? dimension) (trace-plan :no-latents)
            :else {:backend :compiled :dimension dimension
                   :observations (count (filter #(= :observed (:kind %)) sites))
                   ::graph g}))
        (catch clojure.lang.ExceptionInfo e
          (if (= ::analysis/trace-required (:type (ex-data e)))
            (trace-plan (:reason (ex-data e)))
            (throw e))))
      (trace-plan :opaque-factory))))

(defn plan [factory opts]
  (when (and (contains? opts :compiled?) (contains? opts :execution))
    (throw (ex-info "Choose either :execution or :compiled?" {:type ::conflicting-options})))
  (let [mode (if (contains? opts :compiled?)
               (if (:compiled? opts) :compiled :trace)
               (:execution opts :auto))]
    (case mode
      :trace (trace-plan :requested)
      :compiled {:backend :compiled :requested? true}
      :auto (automatic factory opts)
      (throw (ex-info "Expected :auto, :compiled or :trace" {:type ::invalid-execution :execution mode})))))

(defn explain [factory opts]
  (dissoc (plan factory opts) ::graph))

(defn graph [plan]
  (::graph plan))
