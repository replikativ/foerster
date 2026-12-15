(ns org.replikativ.foerster.ordered.interpreter
  "Reference semantics for verified ANF. Branches and loops are interpreted
  directly. An interpretation supplies the meaning of laws and sites."
  (:require [org.replikativ.foerster.analysis.fold :as fold]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.runtime.region :as region]))

(defn- fail [reason detail]
  (throw (ex-info "Ordered interpretation failed" {:reason reason :detail detail})))

(defn- invoke-core [q args]
  ;; This interpreter applies boxed functions. A primitive division by
  ;; floating zero, for instance, can return infinity instead of throwing.
  (when (or (some fold/representation-sensitive? args)
            (and (= q 'clojure.core//)
                 (some #(and (number? %) (zero? %))
                       (if (= 1 (count args)) args (next args)))))
    (fail :ambiguous-primitive q))
  (apply (find-var q) args))

(defn execute
  "Interpret a prepared program. A symbolic interpretation can restrict
  demand for a concrete value via ground. No source expansion or eval."
  [{:keys [params body]} inputs {:keys [ground law site lookup pack] :or {ground identity pack identity}}]
  (when-not (= (count inputs) (count params)) (fail :arity (count inputs)))
  (when-not (every? region/inert? inputs) (fail :opaque-input nil))
  (let [inputs (vec inputs)
        visited (volatile! #{})]
    (letfn [(block [env [_ steps [exit result]]]
              (loop [env env remaining (seq steps)]
                (let [read-value (fn [[k n]]
                                   (case k :lit n :arg (inputs n) :use (env n)))
                      concrete (comp ground read-value)]
                  (if-let [[_ id [op x y z w]] (first remaining)]
                    (let [[transfer value]
                          (case op
                            :branch (block env (if (concrete x) y z))
                            :loop (let [ids (mapv first x)]
                                    (loop [args (mapv (comp read-value second) x)]
                                      (let [[k v :as outcome] (block (into env (zipmap ids args)) y)]
                                        (if (= :again k) (recur v) outcome))))
                            [:return
                             (case op
                               :vector (pack (mapv read-value x))
                               :lookup (lookup (concrete x))
                               :call (invoke-core x (mapv concrete y))
                               :law (law x (mapv read-value y))
                               :factor (site {:kind :factor :source x :weight (concrete y)})
                               (:sample :observe :logpdf :integrate)
                               (let [address (concrete z)]
                                 (when-not address (fail :implicit-address id))
                                 (when (@visited address) (fail :duplicate-address address))
                                 (vswap! visited conj address)
                                 (site (cond-> {:kind op :source x :address address :law (read-value y)}
                                         (#{:observe :logpdf} op) (assoc :value (concrete w))))))])]
                      (if (= :again transfer)
                        [transfer value]
                        (recur (assoc env id value) (next remaining))))
                    (case exit
                      :return [:return (read-value result)]
                      :again [:again (mapv read-value result)])))))]
      (second (block {} body)))))

(defn run
  "Draw using the caller's stream, or score supplied choices by address.
  Record every contribution in source order. An optional observer receives
  the completed prefix even when execution later fails."
  ([program inputs] (run program inputs {}))
  ([program inputs {:keys [choices on-event]}]
   (when (:dialect program) (fail :expected-model (:dialect program)))
   (let [events (volatile! [])
         site (fn [{:keys [kind law address value weight] :as event}]
                (let [v (case kind
                          :factor nil
                          :observe value
                          :sample (if (nil? choices)
                                    (dist/draw law)
                                    (if (contains? choices address)
                                      (get choices address)
                                      (fail :missing-choice address))))
                      score (if (= kind :factor) weight (dist/logpdf law v))
                      entry (assoc event :value v :score score)]
                  (vswap! events conj entry)
                  (when on-event (on-event entry))
                  v))
         result (execute program inputs {:law #(apply (find-var %1) %2) :site site})]
     {:result result :events @events :joint (reduce + 0.0 (map :score @events))})))
