(ns org.replikativ.foerster.ordered.residual
  "Specialize score terms into consecutive, shape-compatible reductions.
  Data and control are fixed for a binding. Active values never drive the host."
  (:require [org.replikativ.foerster.ordered.interpreter :as ir]
            [org.replikativ.foerster.ordered.numeric :as numeric]))

(defn- decline [reason]
  (throw (ex-info "Unsupported numerical score" {:reason reason})))

(defrecord ^:private Expr [tree sign])
(defrecord ^:private Law [family args])
(defrecord ^:private Product [values])

(defn- symbolic? [x]
  (or (instance? Expr x) (instance? Law x) (instance? Product x)))

(defn- ground [x] (if (symbolic? x) (decline :symbolic-demand) x))

(defn- expr [x]
  (cond
    (instance? Expr x) x
    (and (number? x) (Double/isFinite (double x)))
    (->Expr [:data (double x)] (cond (pos? (double x)) :positive (zero? x) :nonnegative))
    :else (decline :expected-scalar)))

(defn- invoke [q [x y :as args]]
  (if-not (some symbolic? args)
    (ir/invoke-core q args)
    (let [{a :tree s :sign} (expr x)
          {b :tree t :sign} (when (= 2 (count args)) (expr y))]
      (case [q (count args)]
        [clojure.core/- 1] (->Expr [:subtract [:literal 0.0] a] nil)
        [clojure.core/- 2] (->Expr [:subtract a b] nil)
        [clojure.core/+ 2] (->Expr [:add a b] (when (and s t)
                                                (if (some #{:positive} [s t]) :positive :nonnegative)))
        [clojure.core/* 2] (if (identical? x y)
                             (->Expr [:square a] :nonnegative)
                             (->Expr [:multiply a b] (when (and s t) :nonnegative)))
        [clojure.core// 2] (if (and (number? y) (not (zero? (double y))))
                             (->Expr [:divide a b] nil)
                             (decline :unsafe-division))
        (decline :unsupported-call)))))

(defn- law [q args]
  (let [[family arity] (case q
                         org.replikativ.foerster.dist/normal [:normal 2]
                         org.replikativ.foerster.dist/cauchy [:cauchy 2]
                         org.replikativ.foerster.dist/bernoulli-logit [:logit 1]
                         (decline :unsupported-law))
        params (mapv expr args)]
    (when-not (= arity (count params)) (decline :law-arity))
    (when (and (= arity 2) (not= :positive (:sign (second params))))
      (decline :unproven-scale))
    (->Law family (mapv :tree params))))

(defn- density [{:keys [family args]} value]
  (let [[mu sd] args]
    (case family
      :logit
      (do (when-not (and (number? value) (or (== value 0) (== value 1)))
            (decline :expected-binary-observation))
          [:subtract [:literal 0.0] [:softplus [:multiply [:data (if (zero? value) 1.0 -1.0)] mu]]])
      (:normal :cauchy)
      (let [z [:divide [:subtract (:tree (expr value)) mu] sd]]
        (case family
          :normal [:subtract [:subtract [:multiply [:literal -0.5] [:square z]] [:log sd]]
                   [:literal (* 0.5 (Math/log (* 2.0 Math/PI)))]]
          :cauchy [:subtract [:literal 0.0]
                   [:add [:log [:multiply [:literal Math/PI] sd]]
                    [:log [:add [:literal 1.0] [:square z]]]]]))
      (decline :invalid-law))))

(defn- row [tree column-op]
  ;; Only data leaves vary between rows. Never infer invariance from equal data.
  (let [values (volatile! [])
        budget (volatile! 512)]
    (letfn [(shape [[op x :as node] depth]
              (when (or (> depth 64) (neg? (vswap! budget dec))) (decline :expression-budget))
              (case op
                :data [column-op (dec (count (vswap! values conj x)))]
                (:theta :literal :carry) node
                :fold (let [[_ id init step] node]
                        (when (= column-op :input) (decline :nested-fold))
                        [:fold id (shape init (inc depth)) step (nth node 4)])
                (into [op] (map #(shape % (inc depth))) (rest node))))]
      [(shape tree 0) @values])))

(defn- columns [rows]
  (mapv (fn [j] (double-array (map #(nth % j) rows))) (range (count (first rows)))))

(defn- fold-body? [[_ steps]]
  (every? (fn [[_ _ [op x yes no]]]
            (case op
              (:call :vector :law) true
              :logpdf (= :observe (:kind x))
              :branch (and (fold-body? yes) (fold-body? no))
              false))
          steps))

(defn- real-state? [x] (or (double? x) (instance? Expr x)))

(defn- run-fold
  "Specialize simultaneous real carries with ground control. Every executed
  observation is still visited and address-checked by the score interpreter.
  A final carry accumulates their scores in execution order."
  [folds sink emit body init step]
  (let [slots (vec (keep-indexed #(when (real-state? %2) %1) init))
        dim (count slots)]
    (if-not (and (pos? dim) (fold-body? body))
      (ir/run-iterations init step)
      (let [carries (mapv #(->Expr [:carry %] nil) (range dim))
            abstract #(reduce (fn [args [slot x]] (assoc args slot x)) % (map vector slots carries))
            terms (volatile! [])]
        (loop [args (abstract init) transition nil rows [] scoring? false]
          (vreset! terms [])
          (vreset! sink #(vswap! terms conj %))
          (let [[k v] (try (step args) (finally (vreset! sink emit)))]
            (if (= :again k)
              (let [states (mapv v slots)
                    scores (seq @terms)]
                (when-not (and (every? real-state? states)
                               (not-any? symbolic? (reduce #(assoc %1 %2 nil) v slots)))
                  (decline :unsupported-carry))
                (let [updates (into [:states] (map #(:tree (expr %))) states)
                      updates (cond-> updates
                                scores (conj (reduce #(vector :add %1 %2) [:carry dim] scores)))
                      [shape data] (row updates :input)]
                  (when (and transition (not= transition shape)) (decline :varying-transition))
                  (recur (abstract v) shape (conj rows data) (boolean scores))))
              (let [out (.indexOf ^java.util.List carries v)]
                (when (or (seq @terms) (and (neg? out) (symbolic? v)))
                  (decline :unsupported-loop-exit))
                [:return
                 (if (empty? rows)
                   (if (neg? out) v (init (slots out)))
                   (let [id (count @folds)
                         initial (into [:states] (map #(:tree (expr (init %)))) slots)
                         initial (cond-> initial scoring? (conj [:literal 0.0]))
                         fold (fn [j] [:fold id initial transition j])]
                     (vswap! folds assoc id {:size (count rows) :columns (columns rows)})
                     (when scoring? (emit [:accumulate (fold dim)]))
                     (if (neg? out) v (->Expr (fold out) nil))))]))))))))

(defn- segment [coords folds rows]
  (let [body (ffirst rows)
        scan? (= :accumulate (first body))
        body (if scan? (second body) body)
        ids (keep (fn [[op id]] (when (= :fold op) id))
                  (tree-seq vector? #(filter vector? (rest %)) body))]
    (numeric/verify-folds!
     (cond-> {:body [(if scan? :ordered-scan :ordered-sum) body] :addresses coords :size (count rows)
              :columns (columns (mapv second rows))}
       (seq ids) (assoc :folds (select-keys folds ids))))))

(defn- specialize*
  "Retain unconstrained continuous latents. Only consecutive terms with
  identical expression structure share a loop. No global score reordering."
  [{:keys [dialect eliminate] :as program} inputs loop-budget folds]
  (when-not (and (= :score dialect) (nil? eliminate)) (decline :expected-full-score))
  (let [coords (volatile! [])
        rows (volatile! [])
        emit #(vswap! rows conj (row % :column))
        sink (volatile! emit)
        site (fn [{:keys [kind law value weight]}]
               (case kind
                 :factor (@sink (:tree (expr weight)))
                 :logpdf (do (when-not (instance? Law law) (decline :invalid-law))
                             (@sink (density law value)))
                 (decline :unsupported-site))
               value)]
    (ir/execute program inputs
                {:ground ground :law law :invoke invoke :site site :loop-budget loop-budget
                 :run-loop (when folds (partial run-fold folds sink emit))
                 :lookup #(->Expr [:theta (dec (count (vswap! coords conj %)))] nil)
                 :pack #(if (some symbolic? %) (->Product %) %)})
    (when (empty? @coords) (decline :no-coordinates))
    (mapv (partial segment @coords (when folds @folds)) (partition-by first @rows))))

(defn specialize
  ([program inputs] (specialize program inputs nil))
  ([program inputs loop-budget] (specialize* program inputs loop-budget nil)))

(defn specialize-folds
  "For targets supporting ordered recurrences. No change to reduction-only backends."
  [program inputs loop-budget]
  (specialize* program inputs loop-budget (volatile! {})))
