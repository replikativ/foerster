(ns org.replikativ.foerster.ordered.joint
  "Fixed joint random walks over straight-line scalar sites. The score IR
  supplies candidates only. Trace replay still evaluates the whole suffix."
  (:require [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.moves.kernel :as k]
            [org.replikativ.foerster.ordered.regions :as regions]
            [org.replikativ.foerster.random :as random]
            [org.replikativ.foerster.runtime.trace :as trace]
            [org.replikativ.spindel.savepoint :as sp]))

(defn- runs [score]
  ;; Only root instructions dominate the normal exit. Never concatenate
  ;; across control flow, an unsupported sample or a region boundary.
  (let [steps (second (:body score))
        laws (into {} (for [[_ id [op q]] steps :when (= :law op)]
                        ;; ANF verifies constructor namespace and metadata.
                        [[:use id] (a/support (symbol (name q)))]))
        events (keep (fn [[_ _ [op source law addr]]]
                       (cond
                         (#{:loop :branch} op) ::fence
                         (and (= :logpdf op) (= :sample (:kind source)))
                         (if (and (= :real (laws law))
                                  (= :lit (first addr)) (keyword? (second addr)))
                           addr ::fence))) steps)]
    (for [run (partition-by #(= ::fence %) events)
          :when (and (not= ::fence (first run)) (< 1 (count run)))]
      (mapv second run))))

(defn groups
  "Ordered fixed-address candidates. Empty means leave ordinary inference
  in place. Does not evaluate the application or train on the live trace."
  [app]
  (if-let [[model] (a/application-parts app)]
    (let [entries (try (regions/discover model)
                       (catch clojure.lang.ExceptionInfo e
                         (if (= :unsupported-definition (:reason (ex-data e))) [] (throw e))))
          scores (keep :score entries)
          counts (frequencies (for [score scores [_ _ [op addr]] (second (:body score))
                                    :when (= :lookup op)] addr))]
      (filterv #(every? (fn [x] (= 1 (counts [:lit x]))) %) (mapcat runs scores)))
    []))

(defn- valid? [addresses targets t]
  (and (not (:trace/pending t)) (not (:trace/error t))
       (= addresses (filterv targets (:trace/order t)))
       (every? (fn [addr]
                 (let [{:keys [value note savepoint] :as e} (get (:trace/entries t) addr)]
                   (and (trace/latent? e) savepoint (sp/anchor? savepoint)
                        (d/continuous? (:dist note))
                        (double? value) (Double/isFinite value))))
               addresses)))

(defn kernel
  "An opt-in transition for one inferred group. Supply a frozen covariance
  in group order. Use with the same application and cover remaining sites
  separately. Only ordinary full-trace MH is supported."
  [app addresses covariance]
  (when-not (and (vector? addresses) (some #{addresses} (groups app)))
    (throw (ex-info "Unverified joint targets" {:reason :unsupported-group :addresses addresses})))
  (let [targets (set addresses)
        law (d/mvn (mapv (constantly 0.0) addresses) covariance)]
    (k/kernel
     1
     (fn [t context]
       (when (or (:until context) (:temperature context)
                 (seq (:policy-options context)) (seq (:constraints context))
                 (not (valid? addresses targets t)))
         (throw (ex-info "Unsupported joint replay" {:reason :unsupported-context})))
       (let [delta (random/in-world-stream (:trace/world t) [::joint addresses (:iteration context)]
                                           #(d/draw law))
             values (zipmap addresses (map + (map #(get-in t [:trace/entries % :value]) addresses) delta))
             ;; Missing or overridden draws have no reverse move. Fail before
             ;; accepting, while mh-step still owns both worlds and cleanup.
             selection (fn [candidate]
                         (if (or (identical? candidate t)
                                 (and (valid? addresses targets candidate)
                                      (every? (fn [[addr v]]
                                                (let [e (get (:trace/entries candidate) addr)]
                                                  (and (= v (:value e)) (:symmetric? (:note e)))))
                                              values)))
                           0.0 ##-Inf))]
         (trace/mh-step t (assoc context
                                 :select (fn [_ _] {:targets targets :log-selection selection})
                                 :propose (fn [sp _] {:value (values (:savepoint/address sp))
                                                      :symmetric? true})))))
     {:samples :all})))
