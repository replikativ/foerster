(ns org.replikativ.foerster.ordered.score
  "Residualize sampling into supplied choices and ordered score terms.
  Optionally integrate one unconditional, literally addressed choice."
  (:require [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.ordered.anf :as anf]
            [org.replikativ.foerster.ordered.conjugacy :as conjugacy]
            [org.replikativ.foerster.ordered.interpreter :as interpreter]))

(defn- decline [reason address]
  (throw (ex-info "Cannot score this program" {:reason reason :address address})))

(defn lower
  "Lower a verified model once. Keep data, retained coordinates, branches
  and loop bounds dynamic. Conjugacy is checked on each executed path."
  ([program] (lower program nil))
  ([{:keys [body next-id dialect] :as program} eliminate]
   (when (or dialect (nil? next-id)) (decline :expected-model eliminate))
   (let [fresh (volatile! (dec next-id))
         selected (volatile! false)]
     (letfn [(block [[_ steps exit] root?]
               [:block (into [] (mapcat #(lower-step % root?)) steps) exit])
             (lower-step [[_ id [op x y z :as expr] :as step] root?]
               (case op
                 :sample
                 (if (and eliminate (= [:lit eliminate] z))
                   (do (when (or @selected (not root?)) (decline :nonunique-root eliminate))
                       (vreset! selected true)
                       [[:bind id [:integrate x y z]]])
                   [[:bind id [:lookup z]]
                    [:bind (vswap! fresh inc) [:logpdf (assoc x :kind :sample) y z [:use id]]]])
                 :observe [[:bind id (assoc expr 0 :logpdf 1 (assoc x :kind :observe))]]
                 :loop [[:bind id [:loop x (block y false)]]]
                 :branch [[:bind id [:branch x (block y false) (block z false)]]]
                 [step]))]
       (let [result (block body true)]
         (when (and (some? eliminate) (not @selected)) (decline :unknown-root eliminate))
         (anf/verify! (assoc program :dialect :score :body result :eliminate eliminate)))))))

(defn- execute-score
  [{:keys [dialect eliminate] :as program} inputs choices collect?]
  (when-not (= :score dialect) (decline :expected-score nil))
  (when-not (map? choices) (decline :expected-choice-map nil))
  (when (and eliminate (contains? choices eliminate)) (decline :eliminated-choice eliminate))
  (let [joint (volatile! 0.0)
        events (when collect? (volatile! []))
        reads (volatile! 0)
        context (when eliminate (conjugacy/reduction-context))
        {:keys [start! predict! conditional? finish restore ground]} context
        lookup (fn [address]
                 (when-not (contains? choices address) (decline :missing-choice address))
                 (vswap! reads inc)
                 (get choices address))
        site (fn [{:keys [kind source law address value weight]}]
               (case kind
                 :integrate (start! law address)
                 :factor (do (vswap! joint + weight)
                             (when events (vswap! events conj {:kind :factor :source source :score weight}))
                             nil)
                 :logpdf
                 (let [predictive? (and context (conditional? law))
                       score (if predictive? (predict! law value)
                                 (dist/logpdf (if context (ground law) law) value))]
                   (vswap! joint + score)
                   (when events
                     (vswap! events conj
                             (cond-> {:kind (:kind source) :address address
                                      :source (dissoc source :kind) :value value :score score}
                               predictive? (assoc :kind :predictive :original-kind (:kind source)))))
                   value)))
        result (interpreter/execute program inputs
                                    (assoc (or context {:law #(apply (find-var %1) %2)})
                                           :lookup lookup :site site))
        summary (when context (finish))
        scores (when events {:joint @joint :events @events})]
    ;; Addresses are unique, so a count mismatch means stale input choices.
    (when-not (= @reads (count choices)) (decline :unused-choices nil))
    (when (and context (conditional? result)) (decline :parameter-escape nil))
    (cond
      (not collect?) @joint
      (nil? context) (assoc scores :result result)
      :else
      (let [{:keys [posterior address]} summary]
        (assoc scores :posterior posterior :address address
               :reconstruct (fn [x] {:result (restore result x)
                                     :choices (assoc choices address x)}))))))

(defn joint
  "Compute the natural-coordinate score without retaining term events."
  [program inputs choices]
  (execute-score program inputs choices false))

(defn evaluate
  "Score natural coordinates and retain ordered terms. A marginal score
  returns predictive terms and a posterior. Reconstruction substitutes
  one posterior draw into the returned value and original choice map."
  [program inputs choices]
  (execute-score program inputs choices true))

(defn reconstruct
  "Draw only when the caller requests a retained sample, using its stream."
  [{:keys [posterior] rebuild :reconstruct}]
  (rebuild (dist/draw posterior)))
