(ns org.replikativ.foerster.ordered.residual
  "Specialize score terms into consecutive, shape-compatible reductions.
  Data and control are fixed for a binding. Active values never drive the host."
  (:require [org.replikativ.foerster.ordered.result :as result]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.ordered.interpreter :as ir]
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
  (cond
    (not-any? symbolic? args) (ir/invoke-core q args)

    ;; Only the contents may be symbolic. Never pass a compiler value to a
    ;; host collection operation or use a latent to decide the layout.
    (= q 'clojure.core/vector) (->Product args)
    (and (= [q (count args)] ['clojure.core/conj 2])
         (or (instance? Product x) (vector? x)))
    (->Product (conj (if (vector? x) x (:values x)) y))
    (and (instance? Product x) (= [q (count args)] ['clojure.core/count 1]))
    (count (:values x))
    (and (instance? Product x) (= [q (count args)] ['clojure.core/nth 2]))
    (if (and (integer? (ground y)) (<= 0 y) (< y (count (:values x))))
      (nth (:values x) y)
      (decline :invalid-index))

    :else
    (let [{a :tree s :sign} (expr x)
          {b :tree t :sign} (when (= 2 (count args)) (expr y))]
      (case [q (count args)]
        [java.lang.Math/exp 1] (->Expr [:exp a] :positive)
        [java.lang.Math/sin 1] (->Expr [:sin a] nil)
        [java.lang.Math/cos 1] (->Expr [:cos a] nil)
        [java.lang.Math/tanh 1] (->Expr [:tanh a] nil)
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

(defn- count-data [x]
  ;; Stay within the exact integer domain of double-valued parameter columns.
  (when-not (dist/standard-lgamma?) (decline :nonstandard-lgamma))
  (when-not (and (number? x) (<= 0 x 9007199254740991)
                 (== x (Math/floor (double x))))
    (decline :expected-count))
  (long x))

(defn- positive-tree [x]
  (let [{:keys [sign tree]} (expr x)]
    (when-not (= :positive sign) (decline :unproven-scale))
    tree))

(defn- law [q [x y :as args]]
  (let [[family arity] (case q
                         org.replikativ.foerster.dist/normal [:normal 2]
                         org.replikativ.foerster.dist/cauchy [:cauchy 2]
                         org.replikativ.foerster.dist/log-normal [:log-normal 2]
                         org.replikativ.foerster.dist/bernoulli-logit [:logit 1]
                         org.replikativ.foerster.dist/binomial-logit [:binomial-logit 2]
                         org.replikativ.foerster.dist/poisson [:poisson 1]
                         org.replikativ.foerster.dist/exponential [:exponential 1]
                         org.replikativ.foerster.dist/zero-inflated [:zero-inflated 2]
                         (decline :unsupported-law))]
    (when-not (= arity (count args)) (decline :law-arity))
    (->Law family
           (case family
             :logit [(:tree (expr x))]
             :binomial-logit [(count-data x) (:tree (expr y))]
             (:exponential :poisson) [(positive-tree x)]
             :zero-inflated
             (do (when-not (and (number? x) (< 0.0 (double x) 1.0)
                                (instance? Law y) (#{:poisson :binomial-logit :logit} (:family y)))
                   (decline :unsupported-mixture))
                 [(double x) y])
             [(:tree (expr x)) (positive-tree y)]))))

(defn- checked-observation [x valid?]
  (when-not (and (number? x) (Double/isFinite (double x)) (valid? (double x)))
    (decline :outside-support))
  (double x))

(defn- log-success [eta]
  [:subtract [:literal 0.0] [:softplus [:multiply [:literal -1.0] eta]]])

(defn- density [{:keys [family args]} value]
  (let [[mu sd] args]
    (case family
      :logit
      (do (when-not (and (number? value) (or (== value 0) (== value 1)))
            (decline :expected-binary-observation))
          [:subtract [:literal 0.0] [:softplus [:multiply [:data (if (zero? value) 1.0 -1.0)] mu]]])
      :binomial-logit
      (let [[n eta] args
            k (count-data value)]
        (when (> k n) (decline :invalid-successes))
        (let [coefficient (- (dist/lgamma (+ n 1.0)) (dist/lgamma (+ k 1.0))
                             (dist/lgamma (+ (- n k) 1.0)))]
          [:subtract [:add [:data coefficient] [:multiply [:data (double k)] (log-success eta)]]
           [:multiply [:data (double (- n k))] [:softplus eta]]]))
      :exponential
      [:subtract [:log mu] [:multiply mu [:data (checked-observation value #(>= % 0.0))]]]
      :poisson
      (let [k (count-data value)]
        [:subtract [:subtract [:multiply [:data (double k)] [:log mu]] mu]
         [:data (dist/lgamma (+ k 1.0))]])
      :zero-inflated
      (let [[p base] args
            inner [:add [:data (Math/log1p (- p))] (density base value)]
            a [:data (Math/log p)]]
        (if (zero? value) [:add a [:softplus [:subtract inner a]]] inner))
      :log-normal
      (let [lx (Math/log (checked-observation value pos?))]
        [:subtract (density (->Law :normal args) lx) [:data lx]])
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

(defn- result-term [x]
  (cond
    (instance? Expr x) (or (:projection x) (decline :missing-projection))
    (instance? Product x) (decline :invalid-scalar)
    (instance? Law x) (decline :escaping-law)
    :else [:constant x]))

(defn- finish-result [dimension calls output]
  ;; Traverse only returned products, once each, in postorder. Recording
  ;; every intermediate conj would copy each prefix of a growing vector.
  (let [refs (java.util.IdentityHashMap.)
        term #(or (.get refs %) (result-term %))]
    (loop [work (list [output false])]
      (if-let [[[v ready?] & more] (seq work)]
        (cond
          (or (not (instance? Product v)) (.containsKey refs v)) (recur more)
          ready? (do (.put refs v [:ref (count @calls)])
                     (vswap! calls conj [:vector (mapv term (:values v))])
                     (recur more))
          :else (recur (reduce (fn [stack x]
                                 (if (instance? Product x) (cons [x false] stack) stack))
                               (cons [v true] more) (:values v))))
        (result/projector dimension @calls (term output))))))

(defn- project-call [calls op args]
  (let [v (invoke op args)]
    ;; nth can return an existing scalar with its projection intact.
    (if (and (instance? Expr v) (nil? (:projection v)))
      (let [id (count @calls)]
        (vswap! calls conj [op (mapv result-term args)])
        (assoc v :projection [:ref id]))
      v)))

(defn- specialize*
  "Retain unconstrained continuous latents. Only consecutive terms with
  identical expression structure share a loop. No global score reordering."
  [{:keys [dialect eliminate] :as program} inputs loop-budget folds natural]
  (when-not (and (= :score dialect) (nil? eliminate)) (decline :expected-full-score))
  (let [coords (volatile! [])
        calls (when natural (volatile! []))
        rows (volatile! [])
        emit #(vswap! rows conj (row % :column))
        sink (volatile! emit)
        ;; An eager law may validate a parameter computed from a latent.
        ;; Dropping an unused constructor would silently drop that check.
        ;; Track instances, since equal parameter trees can occur twice.
        pending (java.util.IdentityHashMap.)
        construct (fn [q args]
                    (let [result (law q args)]
                      (when (some #(or (instance? Law %)
                                       (and (instance? Expr %) (not= :theta (first (:tree %)))))
                                  args)
                        (.put pending result true))
                      result))
        consume (fn consume [law]
                  (when (.remove pending law)
                    (doseq [arg (:args law) :when (instance? Law arg)] (consume arg))))
        site (fn [{:keys [kind source law value weight]}]
               (case kind
                 :factor (@sink (:tree (expr weight)))
                 :logpdf (do (when-not (instance? Law law) (decline :invalid-law))
                             (when (and calls (= :sample (:kind source))
                                        (not (#{:normal :cauchy} (:family law))))
                               (decline :unsupported-site))
                             (consume law)
                             (@sink (density law value)))
                 (decline :unsupported-site))
               value)
        lookup (fn [address]
                 (let [i (count @coords)]
                   (vswap! coords conj address)
                   (cond-> (->Expr [:theta i] nil)
                     calls (assoc :projection [:coordinate i]))))
        ;; A rewritten sample binds its original SSA id to the natural
        ;; value. The score still uses its transformed arithmetic tree.
        bind-value (when (seq natural)
                     (fn [id v]
                       (if-let [address (natural id)]
                         (do (when-not (= address (peek @coords)) (decline :coordinate-order))
                             (assoc v :projection [:coordinate (dec (count @coords))]))
                         v)))
        output (ir/execute program inputs
                           {:ground ground :law construct :site site :loop-budget loop-budget
                            :invoke (if calls (partial project-call calls) invoke)
                            :bind-value bind-value :lookup lookup
                            :run-loop (when folds (partial run-fold folds sink emit))
                            :pack #(if (some symbolic? %) (->Product %) %)})]
    (when-not (.isEmpty pending) (decline :unused-constructor))
    (when (empty? @coords) (decline :no-coordinates))
    (let [segments (mapv (partial segment @coords (when folds @folds)) (partition-by first @rows))]
      (if calls
        {:segments segments :addresses @coords
         :result (finish-result (count @coords) calls output)}
        segments))))

(defn specialize-complete [program inputs loop-budget natural]
  (specialize* program inputs loop-budget nil natural))

(defn specialize
  ([program inputs] (specialize program inputs nil))
  ([program inputs loop-budget] (specialize* program inputs loop-budget nil nil)))

(defn specialize-folds
  "For targets supporting ordered recurrences. No change to reduction-only backends."
  [program inputs loop-budget]
  (specialize* program inputs loop-budget (volatile! {}) nil))
