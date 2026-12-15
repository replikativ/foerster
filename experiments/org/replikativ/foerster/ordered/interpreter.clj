(ns org.replikativ.foerster.ordered.interpreter
  "Reference semantics for verified ANF. Branches and loops are interpreted
  directly. An interpretation supplies the meaning of laws and sites."
  (:require [org.replikativ.foerster.analysis.fold :as fold]
            [org.replikativ.foerster.ordered.math :as math]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.runtime.region :as region]))

(defn- fail [reason detail]
  (throw (ex-info "Ordered interpretation failed" {:reason reason :detail detail})))

(defn invoke-core [q args]
  ;; Binary double arithmetic has explicit representation evidence. It
  ;; preserves a signed zero produced by a previous multiplication.
  (if (and (= 2 (count args)) (every? double? args)
           (every? #(Double/isFinite (double %)) args)
           (#{'clojure.core/+ 'clojure.core/- 'clojure.core/* 'clojure.core//} q))
    (let [x (double (first args)) y (double (second args))]
      (case q
        clojure.core/+ (+ x y)
        clojure.core/- (- x y)
        clojure.core/* (* x y)
        clojure.core// (if (zero? y) (fail :ambiguous-primitive q) (/ x y))))
    (do
      ;; Host overloads with mixed operands and division by zero can
      ;; disagree with boxed calls. Leave these outside the reference.
      (when (or (some fold/representation-sensitive? args)
                (and (= q 'clojure.core//)
                     (some #(and (number? %) (zero? %))
                           (if (= 1 (count args)) args (next args)))))
        (fail :ambiguous-primitive q))
      (if-let [^java.lang.reflect.Method method (math/operation q (count args))]
        (.invoke method nil (to-array args))
        (apply (find-var q) args)))))

(defn run-iterations [init step]
  (loop [args init]
    (let [[k v :as outcome] (step args)]
      (if (= :again k) (recur v) outcome))))

(defn execute
  "Interpret a prepared program. A symbolic interpretation can restrict
  demand for a concrete value via ground. No source expansion or eval."
  [{:keys [params body]} inputs {:keys [ground law site lookup pack invoke loop-budget run-loop bind-value] :or {ground identity pack identity}}]
  (when-not (= (count inputs) (count params)) (fail :arity (count inputs)))
  (when-not (every? region/inert? inputs) (fail :opaque-input nil))
  (let [inputs (vec inputs)
        remaining-iterations (when loop-budget (volatile! loop-budget))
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
                            :loop
                            (let [ids (mapv first x)
                                  init (mapv (comp read-value second) x)
                                  step (fn [args]
                                         (when (and remaining-iterations (neg? (vswap! remaining-iterations dec)))
                                           (fail :loop-budget loop-budget))
                                         (block (into env (zipmap ids args)) y))]
                              (if run-loop
                                (run-loop y init step)
                                (run-iterations init step)))
                            [:return
                             (case op
                               :vector (pack (mapv read-value x))
                               :lookup (lookup (concrete x))
                               :call (if invoke (invoke x (mapv read-value y))
                                         (invoke-core x (mapv concrete y)))
                               :law (law x (mapv read-value y))
                               :factor (site {:kind :factor :source x :weight (concrete y)})
                               (:sample :observe :logpdf :integrate)
                               (let [address (concrete z)]
                                 (when-not address (fail :implicit-address id))
                                 (when (@visited address) (fail :duplicate-address address))
                                 (vswap! visited conj address)
                                 (site (cond-> {:kind op :source x :address address :law (read-value y)}
                                         (= :observe op) (assoc :value (concrete w))
                                         (= :logpdf op) (assoc :value (if (= :sample (:kind x))
                                                                        (read-value w)
                                                                        (concrete w)))))))])]
                      (if (= :again transfer)
                        [transfer value]
                        (recur (assoc env id (if bind-value (bind-value id value) value)) (next remaining))))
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
