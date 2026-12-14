(ns org.replikativ.foerster.inference.compiled-tempering
  "The numeric particle backend for the shared tempering path. A particle
  [coordinates scores] is immutable after publication, even when resampling
  selects it repeatedly. Proposals allocate their own two arrays."
  (:require [org.replikativ.foerster.analysis :as analysis]
            [org.replikativ.foerster.contract :as contract]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.inference.compiled :as compiled]
            [org.replikativ.foerster.inference.tempering :as tp]
            [org.replikativ.foerster.inference.worlds :as worlds]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.foerster.population.path :as path]
            [org.replikativ.foerster.population.theta :as theta]
            [org.replikativ.foerster.random :as random]
            [org.replikativ.foerster.runtime.execution :as execution]
            [org.replikativ.foerster.runtime.lifetime :as lt]
            [org.replikativ.foerster.weights :as weights]))

(set! *warn-on-reflection* true)

(def ^:private gaussian (d/normal 0.0 1.0))

(defn- means [particles dim]
  (let [out (double-array dim)
        n (count particles)]
    (doseq [[^doubles x] particles]
      (dotimes [j dim] (aset out j (+ (aget out j) (aget x j)))))
    (dotimes [j dim] (aset out j (/ (aget out j) n)))
    out))

(defn- fit [particles dim]
  (let [n (count particles)
        ^doubles mu (means particles dim)
        cov (mapv (fn [j]
                    (mapv (fn [k]
                            (+ (if (= j k) 1e-6 0.0)
                               (/ (reduce (fn [sum [^doubles x]]
                                            (+ sum (* (- (aget x j) (aget mu j)) (- (aget x k) (aget mu k)))))
                                          0.0 particles) n)))
                          (range dim))) (range dim))
        l (:chol (d/mvn (vec mu) cov))]
    [mu (object-array (map double-array l))]))

(defn- prefix-dot ^double [^doubles row ^doubles z ^long end]
  (loop [j 0 total 0.0]
    (if (= j end) total
        (recur (inc j) (+ total (* (aget row j) (aget z j)))))))

(defn- log-q ^double [^doubles x ^doubles mu ^objects chol ^doubles z]
  ;; Only differences under a single frozen Gaussian are used.
  (dotimes [j (alength x)]
    (let [^doubles row (aget chol j)]
      (aset z j (/ (- (aget x j) (aget mu j) (prefix-dot row z j)) (aget row j)))))
  (* -0.5 (prefix-dot z z (alength z))))

(defn- proposal-fn
  "Fit once to the selected population. Return fresh coordinates and the
  reverse minus forward log proposal density. Scratch is private to this
  sequential batch."
  [particles dim {:keys [proposal scale]}]
  (case proposal
    :independent
    (let [[^doubles mu ^objects chol] (fit particles dim)
          z (double-array dim)]
      (fn [^doubles x]
        (let [y (double-array dim)]
          (dotimes [j dim]
            (aset z j (double (d/draw gaussian)))
            (aset y j (+ (aget mu j) (prefix-dot (aget chol j) z (inc j)))))
          (let [forward (* -0.5 (prefix-dot z z dim))]
            [y (- (log-q x mu chol z) forward)]))))

    :random-walk
    (let [scales (double-array (theta/theta-scales (mapv (comp vec first) particles) scale))]
      (fn [^doubles x]
        (let [y (aclone x)]
          (dotimes [j dim]
            (aset y j (+ (aget x j) (* (aget scales j) (double (d/draw gaussian))))))
          [y 0.0])))))

(defn- target ^double [^doubles scores ^double beta]
  (+ (aget scores 0) (* beta (aget scores 1))))

(defn- sweep [{:keys [score! size]} particles beta propose stats opts]
  (let [moved (mapv (fn [[x current :as old]]
                      (lt/check! opts)
                      (let [[y correction] (propose x)
                            scores (score! y (double-array size))
                            ratio (+ (- (target scores beta) (target current beta)) correction)]
                        (if (< (Math/log (random/uniform01)) ratio) [y scores] old)))
                    particles)
        accepted (reduce + 0 (map #(if (identical? %1 %2) 0 1) particles moved))]
    (swap! stats #(-> % (update :moves + (count particles)) (update :accepted + accepted)))
    moved))

(defn- correlations [before after ^doubles mu]
  (let [dim (alength mu)
        ^doubles mean (means after dim)
        aa (double-array dim) bb (double-array dim) ab (double-array dim)]
    (dotimes [i (count before)]
      (let [^doubles a (first (nth before i))
            ^doubles b (first (nth after i))]
        (dotimes [j dim]
          (let [x (- (aget a j) (aget mu j))
                y (- (aget b j) (aget mean j))]
            (aset aa j (+ (aget aa j) (* x x)))
            (aset bb j (+ (aget bb j) (* y y)))
            (aset ab j (+ (aget ab j) (* x y)))))))
    (mapv (fn [j]
            ;; A constant coordinate supplies no evidence of further improvement.
            (let [denom (Math/sqrt (* (aget aa j) (aget bb j)))]
              (if (pos? denom) (Math/abs (/ (aget ab j) denom)) 0.0)))
          (range dim))))

(defn- move-batch [plan starts beta steps stats {:keys [moves] :as opts}]
  (let [dim (count (:addresses plan))
        fixed? (some? moves)
        propose (when (and (pos? steps) (not= 0 moves)) (proposal-fn starts dim opts))
        move (fn [initial]
               (let [mu (when-not fixed? (means initial dim))]
                 (loop [particles initial i 0 previous (repeat dim 2.0)]
                   (cond
                     (and fixed? (= i moves)) particles
                     (and (not fixed?) (= i 100))
                     (throw (ex-info "Mutation did not decorrelate" {:type ::move-limit :beta beta}))
                     :else
                     (let [next (sweep plan particles beta propose stats opts)]
                       (if fixed?
                         (recur next (inc i) nil)
                         (let [corr (correlations initial next mu)
                               improved (count (filter #(> % 0.01) (map - previous corr)))]
                           (if (> improved (* 0.9 dim))
                             (recur next (inc i) corr)
                             next))))))))]
    (loop [i 0 particles starts chains (vec (repeat (count starts) []))]
      (if (= i steps)
        {:chains chains}
        (let [moved (move particles)]
          (recur (inc i) moved (mapv conj chains moved)))))))

(defn- run-population [{:keys [draw score! size addresses sites result] :as plan} n
                       {:keys [ess-target seed] :as opts}]
  (lt/check! opts)
  (let [trace (compiled/trace-writer addresses sites)
        stats (atom {:moves 0 :accepted 0})
        init #(do (lt/check! opts)
                  (let [x (draw)] [x (score! x (double-array size))]))
        particles (random/with-stream* seed ::initial #(vec (repeatedly n init)))
        schedule (tp/likelihood-path (fn [[_ ^doubles scores]] (aget scores 1)) ess-target)
        backend {:move (fn [starts beta k steps]
                         (fn [resolve reject]
                           (let [batch (try
                                         (lt/check! opts)
                                         (random/with-stream* seed [::move k]
                                           #(move-batch plan starts beta steps stats opts))
                                         (catch Throwable e e))]
                             (if (instance? Throwable batch) (reject batch) (resolve batch)))))}
        final (path/run-sync
               (path/run {:particles particles :mass (weights/uniform n) :position 0.0}
                         schedule backend (assoc opts :n n :keys {:resample ::resample})))
        publish (fn [[x scores]]
                  (lt/check! opts)
                  [(m/sample-particle (result x) (trace x scores)) 0.0])]
    (-> (m/empirical (mapv publish (:particles final)))
        (assoc :log-normalizer (get-in final [:mass :log-mass])
               :temperatures (:positions final)
               :rejuvenation @stats)
        (update :inference-contract contract/adapted :population))))

(defn tempered
  "A CPS operation on a compile-pointwise plan. Each independent population
  runs on one executor worker. Use the normal trace path for bounded or
  unknown latent support and for models that need worlds."
  [plan n {:keys [executor moves proposal scale ess-target waste-free max-steps seed]
           :or {proposal :independent ess-target 0.5 max-steps 1000} :as opts}]
  (worlds/check-options! opts #{:executor :seed :proposal :scale :ess-target :moves :waste-free :max-steps})
  (when-not (and (:score! plan) (seq (:addresses plan))
                 (every? #(= :real (analysis/support (:ctor %)))
                         (filter #(= :latent (:kind %)) (:sites plan))))
    (throw (ex-info "Compiled tempering requires real-line latent sites"
                    {:type ::unsupported-latents})))
  (when-not (and (pos-int? n) (>= n 2) (pos-int? max-steps)
                 (or (nil? waste-free) (and (pos-int? waste-free) (zero? (mod n waste-free))
                                            (or (= 0 moves) (< waste-free n))))
                 (or (nil? moves) (nat-int? moves))
                 (number? ess-target) (< 0.0 ess-target 1.0)
                 (#{:independent :random-walk} proposal)
                 (or (nil? scale) (and (= :random-walk proposal) (number? scale)
                                       (Double/isFinite (double scale)) (pos? scale))))
    (throw (ex-info "Invalid compiled tempering options" {:type ::invalid-options :particles n})))
  (fn [resolve reject]
    (let [started (volatile! false)]
      (try
        ;; Capture the initiating stream before handing work to the executor.
        (let [options (assoc opts :seed (or seed (random/fresh-seed))
                             :proposal proposal :scale (or scale 2.38)
                             :ess-target ess-target :max-steps max-steps)]
          (execution/spread!
           executor 1
           (fn [_]
             (vreset! started true)
             (let [outcome (try (run-population plan n options) (catch Throwable t t))]
               (if (instance? Throwable outcome) (reject outcome) (resolve outcome))))))
        (catch Throwable t
          ;; Inline executors can propagate a continuation exception here.
          (if @started (throw t) (reject t)))))))
