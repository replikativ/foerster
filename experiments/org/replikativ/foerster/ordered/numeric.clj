(ns org.replikativ.foerster.ordered.numeric
  "Specialize a Gaussian score program over data, leaving real coordinates
  symbolic. The residual is a closed scalar expression reduced in site order.
  A column always varies over rows, even if this dataset happens to be constant."
  (:require [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.ordered.interpreter :as ir]
            [org.replikativ.foerster.ordered.language :as lang]
            [pattern.nanopass.dialect :refer [def-dialect]]))

(def-dialect NumericRegion
  (terminals [id nat-int?] [n double?])
  (Expr [e :enforce]
        [:theta ?id] [:column ?id] [:literal ?n]
        [:fold ?id [:states (?:* e:init)] [:states (?:* e:step)] ?id:out] [:carry ?id] [:input ?id]
        [:add ?e:l ?e:r] [:subtract ?e:l ?e:r]
        [:multiply ?e:l ?e:r] [:divide ?e:l ?e:r] [:square ?e] [:log ?e] [:softplus ?e]
        [:exp ?e] [:sin ?e] [:cos ?e] [:tanh ?e])
  (Reduction [r :enforce] [:ordered-sum ?e] [:ordered-scan ?e])
  (entry Reduction))

(defn- decline [reason]
  (throw (ex-info "Invalid numerical region" {:reason reason})))

(defn- scalar [x]
  (if (and (number? x) (Double/isFinite (double x))) (double x)
      (decline :expected-finite-scalar)))

(defrecord ^:private Affine [offset terms])
(defrecord ^:private Gaussian [mean sd])
(defrecord ^:private ResultVector [items])

(defn- linear [x] (if (instance? Affine x) x (->Affine (scalar x) {})))

(defn- plus [a b]
  (let [a (linear a) b (linear b)]
    (->Affine (scalar (+ (:offset a) (:offset b)))
              (merge-with #(scalar (+ %1 %2)) (:terms a) (:terms b)))))

(defn- scale [k x]
  (let [k (scalar k) x (linear x)]
    (->Affine (scalar (* k (:offset x))) (update-vals (:terms x) #(scalar (* k %))))))

(defn- affine-call [q [x y :as args]]
  (case [q (count args)]
    [clojure.core/+ 2] (plus x y)
    [clojure.core/- 1] (scale -1.0 x)
    [clojure.core/- 2] (plus x (scale -1.0 y))
    [clojure.core/* 2] (if (number? x) (scale x y) (scale y x))
    [clojure.core// 2] (scale (/ 1.0 (scalar y)) x)
    (decline :non-affine-call)))

(defn- reduction [dimension]
  ;; Column 0 is the normalizer, 1 the scale, 2 the residual intercept.
  (let [residual (reduce (fn [s j] [:add s [:multiply [:column (+ j 3)] [:theta j]]])
                         [:column 2] (range dimension))]
    [:ordered-sum [:subtract [:column 0]
                   [:multiply [:literal 0.5] [:square [:divide residual [:column 1]]]]]]))

(def ^:private doubles-class (class (double-array 0)))

(defn- additive-scan?
  "The incoming score must have unit derivative and cannot drive a state."
  [[op _ init step out]]
  (let [score [:carry out]]
    (and (= :fold op) (= out (- (count init) 2))
         (= [:literal 0.0] (peek init))
         (= 1 (count (filter #{score} (tree-seq vector? rest step))))
         (loop [[k lhs :as node] (peek step)]
           (if (= :add k) (recur lhs) (= score node))))))

(defn verify-folds!
  "Check the entire region before a backend reads a column or emits code."
  [{:keys [body columns addresses size] :as region}]
  (lang/check! NumericRegion body)
  (when-not (and (pos-int? size) (<= size Integer/MAX_VALUE)
                 (vector? addresses) (seq addresses)
                 (= (count addresses) (count (set addresses)))
                 (vector? columns)
                 (every? #(and (instance? doubles-class %)
                               (= size (alength ^doubles %))) columns))
    (decline :invalid-layout))
  (when (and (contains? region :folds) (not (map? (:folds region))))
    (decline :invalid-fold))
  (when (and (= :ordered-scan (first body))
             (not (and (= size 1) (additive-scan? (second body)))))
    (decline :invalid-scan))
  (letfn [(check [[op x y z out] series]
            (case op
              :fold
              (let [{n :size xs :columns :as data} (get (:folds region) x)]
                (when (or series (not= (count y) (count z)) (>= out (dec (count y)))
                          (not (pos-int? n)) (> n Integer/MAX_VALUE)
                          (not (vector? xs))
                          (not-every? #(and (instance? doubles-class %)
                                            (= n (alength ^doubles %))) xs))
                  (decline :invalid-fold))
                (doseq [init (rest y)] (check init nil))
                (doseq [step (rest z)] (check step (assoc data :arity (dec (count y))))))
              :carry (when (>= x (:arity series 0)) (decline :unbound-carry))
              :input (when (>= x (count (:columns series))) (decline :invalid-input))
              :theta (when (>= x (count addresses)) (decline :invalid-coordinate))
              :column (when (or series (>= x (count columns))) (decline :invalid-column))
              :literal (scalar x)
              (:square :log :softplus :exp :sin :cos :tanh) (check x series)
              (do (check x series) (check y series))))]
    (check (second body) nil))
  region)

(defn verify!
  "The existing reduction ABI has no bindings for fold inputs."
  [region]
  (when (or (contains? region :folds) (= :ordered-scan (first (:body region)))) (decline :unsupported-fold))
  (verify-folds! region))

(defn- advance
  "Gaussian conditioning with a symbolic mean. A shared latent induces
  correlated observations. Each innovation updates the next row's mean."
  [{:keys [mean sd]} noise y]
  (let [total (Math/hypot sd noise)
        a (/ noise total)
        b (/ sd total)]
    (when-not (and (Double/isFinite total) (pos? (* a a)) (pos? (* b b))
                   (pos? (* sd a)))
      (decline :numerical-range))
    [(->Gaussian mean total)
     (->Gaussian (plus (scale (* a a) mean) (scale (* b b) y)) (* sd a))]))

(defn specialize
  "Bind one dataset. Only coordinate-independent control, scales and
  addresses can be resolved here. The original score owns reconstruction."
  [{:keys [dialect] :as program} inputs]
  (when-not (= dialect :score) (decline :expected-score))
  (let [coords (volatile! [])
        rows (volatile! [])
        delayed (Object.)
        posterior (volatile! nil)
        symbolic? #(or (identical? delayed %) (instance? Affine %)
                       (instance? Gaussian %) (instance? ResultVector %))
        ground (fn [x] (if (symbolic? x) (decline :symbolic-demand) x))
        lookup (fn [address]
                 (let [j (count @coords)]
                   (vswap! coords conj address)
                   (->Affine 0.0 {j 1.0})))
        invoke (fn [q args]
                 (if (some symbolic? args)
                   (affine-call q args)
                   (ir/invoke-core q args)))
        law (fn [q [mu sd :as args]]
              (when-not (and (= q 'org.replikativ.foerster.dist/normal) (= 2 (count args)))
                (decline :unsupported-law))
              (let [sd (:sigma (dist/normal 0 (ground sd)))]
                (->Gaussian (if (identical? mu delayed) mu (linear mu)) sd)))
        site (fn [{:keys [kind law value weight]}]
               (when (and (not= :factor kind) (not (instance? Gaussian law)))
                 (decline :invalid-law))
               (case kind
                 :integrate (do (vreset! posterior law) delayed)
                 :factor (do (vswap! rows conj [(scalar weight) 1.0 (linear 0.0)]) nil)
                 :logpdf
                 (let [{:keys [mean sd]}
                       (if (identical? delayed (:mean law))
                         (let [[predict next-state] (advance @posterior (:sd law) value)]
                           (vreset! posterior next-state)
                           predict)
                         law)
                       residual (plus value (scale -1.0 mean))
                       constant (dist/logpdf (dist/normal 0 sd) 0.0)]
                   (vswap! rows conj [constant sd residual])
                   value)))]
    (ir/execute program inputs
                {:lookup lookup :ground ground :invoke invoke :law law :site site
                 :pack #(if (some symbolic? %) (->ResultVector %) %)})
    (let [dimension (count @coords)
          size (count @rows)]
      (when (zero? dimension) (decline :no-coordinates))
      ;; This dense layout is intended for few coordinates, many data rows.
      (when (or (> dimension 64) (> (* size (+ 3 dimension)) 10000000)) (decline :dense-layout-budget))
      (let [cols (vec (repeatedly (+ 3 dimension) #(double-array size)))]
        (doseq [[i [constant sd {:keys [offset terms]}]] (map-indexed vector @rows)]
          (aset ^doubles (cols 0) i (double constant))
          (aset ^doubles (cols 1) i (double sd))
          (aset ^doubles (cols 2) i (double offset))
          (doseq [[j k] terms] (aset ^doubles (cols (+ j 3)) i (double k))))
        (verify! {:addresses @coords :size size :columns cols :body (reduction dimension)})))))

(defn- accumulate
  [{:keys [columns size body addresses folds]} theta initial]
  (when-not (= (count theta) (count addresses)) (decline :dimension))
  (letfn [(value [i data carry [op x y z out]]
            (case op
              :fold (let [{n :size xs :columns} (folds x)]
                      (loop [j 0 state (mapv #(value i data carry %) (rest y))]
                        (if (< j n)
                          (recur (inc j) (mapv #(value j xs state %) (rest z)))
                          (state out))))
              :carry (carry x)
              (:input :column) (aget ^doubles (data x) i)
              :literal x
              :theta (scalar (nth theta x))
              :exp (Math/exp (double (value i data carry x)))
              :sin (Math/sin (double (value i data carry x)))
              :cos (Math/cos (double (value i data carry x)))
              :tanh (Math/tanh (double (value i data carry x)))
              :log (Math/log (double (value i data carry x)))
              :softplus (let [v (double (value i data carry x))]
                          (+ (max v 0.0) (Math/log1p (Math/exp (- (abs v))))))
              :square (let [v (value i data carry x)] (* v v))
              :add (+ (value i data carry x) (value i data carry y))
              :subtract (- (value i data carry x) (value i data carry y))
              :multiply (* (value i data carry x) (value i data carry y))
              :divide (/ (value i data carry x) (value i data carry y))))]
    (scalar
     (if (= :ordered-scan (first body))
       (let [[_ _ _ _ out :as fold] (second body)]
         (value 0 columns nil (assoc-in fold [2 (inc out)] [:literal initial])))
       (reduce (fn [s i] (+ s (value i columns nil (second body)))) initial (range size))))))

(defn interpret [region theta]
  (accumulate region theta 0.0))

(defn interpret-series
  "Preserve addition order across ordinary reductions and observation scans."
  [regions theta]
  (reduce (fn [s region] (accumulate region theta s)) 0.0 regions))
