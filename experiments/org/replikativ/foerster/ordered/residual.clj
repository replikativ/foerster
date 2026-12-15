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

(defn- row [tree]
  ;; Only data leaves vary between rows. Never infer invariance from equal data.
  (let [values (volatile! [])
        budget (volatile! 512)]
    (letfn [(shape [[op x :as node] depth]
              (when (or (> depth 64) (neg? (vswap! budget dec))) (decline :expression-budget))
              (case op
                :data [:column (dec (count (vswap! values conj x)))]
                (:theta :literal) node
                (into [op] (map #(shape % (inc depth))) (rest node))))]
      [(shape tree 0) @values])))

(defn- segment [coords rows]
  (let [[body values] (first rows)]
    (numeric/verify!
     {:body [:ordered-sum body] :addresses coords :size (count rows)
      :columns (mapv (fn [j] (double-array (map #(nth (second %) j) rows))) (range (count values)))})))

(defn specialize
  "Retain unconstrained continuous latents. Only consecutive terms with
  identical expression structure share a loop. No global score reordering."
  ([program inputs] (specialize program inputs nil))
  ([{:keys [dialect eliminate] :as program} inputs loop-budget]
   (when-not (and (= :score dialect) (nil? eliminate)) (decline :expected-full-score))
   (let [coords (volatile! [])
         rows (volatile! [])
         site (fn [{:keys [kind law value weight]}]
                (case kind
                  :factor (vswap! rows conj (row (:tree (expr weight))))
                  :logpdf (do (when-not (instance? Law law) (decline :invalid-law))
                              (vswap! rows conj (row (density law value))))
                  (decline :unsupported-site))
                value)]
     (ir/execute program inputs
                 {:ground ground :law law :invoke invoke :site site :loop-budget loop-budget
                  :lookup #(->Expr [:theta (dec (count (vswap! coords conj %)))] nil)
                  :pack #(if (some symbolic? %) (->Product %) %)})
     (when (empty? @coords) (decline :no-coordinates))
     (mapv (partial segment @coords) (partition-by first @rows)))))
