(ns org.replikativ.foerster.ordered.complete
  "Experimental whole-score planning. No partial region or trace can enter
  through this boundary. The only result ABI is the ordered sample vector."
  (:require [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.ordered.anf :as anf]
            [org.replikativ.foerster.ordered.residual :as residual]
            [org.replikativ.foerster.ordered.score :as score]))

(defn- refuse [reason]
  (throw (ex-info "Cannot prepare a whole numerical chain" {:reason reason})))

(defn- coordinates [steps result]
  (let [defs (into {} (map (fn [[_ id op]] [[:use id] op])) steps)
        samples (vec (for [[_ id [op _ law addr]] steps :when (= :sample op)]
                       (let [[kind ctor args] (defs law)]
                         (when-not (and (= :law kind) (= :real (a/support (symbol (name ctor))))
                                        (= :lit (first addr)) (keyword? (second addr)))
                           (refuse :unsupported-site))
                         {:id id :address (second addr) :mean (first args) :scale (second args) :ctor ctor})))
        [op args] (defs result)]
    (when-not (and (seq samples) (= :vector op) (= args (mapv #(vector :use (:id %)) samples)))
      (refuse :result-layout))
    samples))

(defn- offsets [samples]
  ;; x_i = x_parent + scale_i * z_i is triangular. Restrict the first
  ;; implementation to direct parent references and positive literals.
  (let [indices (zipmap (map #(vector :use (:id %)) samples) (range))]
    (vec (for [[i {:keys [mean scale ctor id]}] (map-indexed vector samples)
               :let [parent (indices mean) [kind sd] scale]
               :when (and (some? parent) (< parent i) (= ctor 'org.replikativ.foerster.dist/normal)
                          (= kind :lit) (number? sd) (pos? (double sd)) (Double/isFinite (double sd)))]
           {:id id :index i :parent parent :mean mean :sd (double sd)}))))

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

(defn plan
  "Require a closed, inspectable application. Specialize the entire score
  in source order. Never fill missing score terms from a discovered region.
  With noncentering, chain coordinates are internal and decode restores
  the model result. Static data and execution budget are checked by the
  residual interpreter."
  ([app] (plan app {}))
  ([app {:keys [noncenter?]}]
   (let [[model inputs] (or (a/application-parts app) (refuse :opaque-factory))
         original (anf/prepare model)
         [_ steps [_ result]] (:body original)
         samples (coordinates steps result)
         addresses (mapv :address samples)
         changes (if noncenter? (offsets samples) [])
         model-ir (if (seq changes) (rewrite original changes) original)
         program (score/lower model-ir)
         segments (residual/specialize program inputs 100000)]
     ;; A nested sample that executed would add a coordinate. Symbolic
     ;; branching and address or loop demands already decline in specialize.
     (when-not (= addresses (:addresses (first segments))) (refuse :unaccounted-choice))
     {:addresses addresses :segments segments :program program :inputs inputs
      :noncentered (mapv #(addresses (:index %)) changes)
      :decode (fn [q]
                (when-not (= (count addresses) (count q)) (refuse :dimension))
                (reduce (fn [xs {:keys [index parent sd]}]
                          (let [x (+ (xs parent) (* sd (xs index)))]
                            (when-not (Double/isFinite (double x)) (refuse :numerical-range))
                            (assoc xs index x)))
                        (vec q) changes))})))
