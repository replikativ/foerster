(ns org.replikativ.foerster.ordered.complete
  "Experimental whole-score planning. No partial region or trace can enter
  through this boundary. The result is a projection of natural coordinates."
  (:require [org.replikativ.foerster.ordered.plan :as structure]
            [org.replikativ.foerster.ordered.anf :as anf]
            [org.replikativ.foerster.ordered.residual :as residual]
            [org.replikativ.foerster.ordered.score :as score]))

(defn- refuse [reason]
  (throw (ex-info "Cannot prepare a whole numerical chain" {:reason reason})))

(defn- offsets [samples]
  ;; x_i = x_parent + scale_i * z_i is triangular. Restrict the first
  ;; implementation to direct parent references and positive literals.
  (let [indices (zipmap (map #(vector :use (:id %)) samples) (range))]
    (vec (for [[i {:keys [ctor id] [mean scale] :params}] (map-indexed vector samples)
               :let [parent (indices mean) [kind sd] scale]
               :when (and (some? parent) (< parent i) (:real? (samples i)) (:real? (samples parent))
                          (= ctor 'org.replikativ.foerster.dist/normal)
                          (= kind :lit) (number? sd) (pos? (double sd)) (Double/isFinite (double sd)))]
           {:id id :address (:address (samples i)) :parent-address (:address (samples parent))
            :mean mean :sd (double sd)}))))

(defn- rewrite [{:keys [next-id] :as program} changes]
  (let [fresh (volatile! (dec next-id))
        by-id (into {} (map (juxt :id identity)) changes)]
    (letfn [(lower [[_ id [op source _ addr] :as step]]
              (if-let [{:keys [mean sd]} (by-id id)]
                (let [law (vswap! fresh inc) z (vswap! fresh inc) delta (vswap! fresh inc)]
                  ;; Preserve the original law evaluation. The new standard
                  ;; normal includes the triangular change-of-variables term.
                  [[:bind law [:law 'org.replikativ.foerster.dist/normal [[:lit 0.0] [:lit 1.0]]]]
                   [:bind z [op source [:use law] addr]]
                   [:bind delta [:call 'clojure.core/* [[:lit sd] [:use z]]]]
                   [:bind id [:call 'clojure.core/+ [mean [:use delta]]]]])
                [step]))]
      (anf/verify! (update-in program [:body 1] #(into [] (mapcat lower) %))))))

(defn- numerical-projection [model changes program]
  ;; Noncentering deliberately leaves the source Normal in the reference
  ;; program. Its positive literal scale is checked by offsets and its mean
  ;; is a parent coordinate checked by decode. Remove only replaced laws
  ;; with no remaining use, never arbitrary discarded constructors.
  (let [replaced (set (map :id changes))
        original (into #{} (keep (fn [[_ id [op _ law]]]
                                   (when (and (= op :sample) (replaced id)) law)))
                       (second (:body model)))
        live (into #{} (filter original) (tree-seq vector? seq (:body program)))]
    (anf/verify!
     (update-in program [:body 1]
                (fn [steps]
                  (filterv (fn [[_ id]]
                             (let [ref [:use id]]
                               (or (not (original ref)) (live ref))))
                           steps))))))

(defn- finite-coordinate [v]
  (when-not (and (number? v) (Double/isFinite (double v))) (refuse :numerical-range))
  (double v))

(defn plan
  "Require a closed, inspectable application. Specialize the entire score
  in source order. Never fill missing score terms from a discovered region.
  With noncentering, chain coordinates are internal and decode restores
  natural coordinates. Apply result only to retained draws. The residual
  interpreter checks static data and the execution budget."
  ([app] (plan app {}))
  ([app {:keys [noncenter?]}]
   (let [[{:keys [model samples] lowered :score} inputs] (structure/whole app)
         changes (if noncenter? (offsets samples) [])
         program (if (seq changes) (score/lower (rewrite model changes)) @lowered)
         target (if (seq changes) (numerical-projection model changes program) program)
         natural (into {} (map (juxt :id :address)) changes)
         {:keys [addresses segments result]} (residual/specialize-complete target inputs 100000 natural)
         indices (zipmap addresses (range))
         changes (mapv #(assoc % :index (indices (:address %))
                               :parent (indices (:parent-address %))) changes)]
     {:addresses addresses :segments segments :program program :inputs inputs
      :noncentered (mapv :address changes) :result result
      :decode (fn [q]
                (when-not (= (count addresses) (count q)) (refuse :dimension))
                (reduce (fn [xs {:keys [index parent sd]}]
                          (let [x (+ (xs parent) (* sd (xs index)))]
                            (assoc xs index (finite-coordinate x))))
                        (mapv finite-coordinate q) changes))})))
