(ns org.replikativ.foerster.smcp3-test
  "SMCP3 move-reweight steps against exact answers: a random walk on a
  static parameter, a kernel that revises the previous state of a random
  walk (checked against the Kalman filter), and a data-driven independent
  proposal equal to the posterior, whose weights stay equal."
  (:require [org.replikativ.foerster.random :as random]
            [org.replikativ.foerster.runtime.trace :as itrace]
            [clojure.test :refer [deftest is]]
            [org.replikativ.foerster.benchmark-test :as b]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.effects :refer [observe sample factor]]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.foerster.inference.smc :as smc]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.moves.kernel :as k]
            [org.replikativ.foerster.moves.pair :as pair]
            [org.replikativ.foerster.moves.transport :as transport]
            [org.replikativ.spindel.core :as spindel :refer [task]]))

(def ^:private ys
  (let [r (java.util.Random. 3)] (vec (repeatedly 30 #(+ 0.7 (.nextGaussian r))))))

(defn- static-model []
  (task (let [mu (sample (dist/normal 0.0 1.0) :id :mu)]
          (loop [i 0]
            (when (< i (count ys))
              (observe (dist/normal mu 1.0) (nth ys i) :id [:y i])
              (recur (inc i))))
          mu)))

(def ^:private truth [(/ (reduce + ys) (inc (count ys))) (Math/sqrt (/ 1.0 (inc (count ys))))])

(def ^:private log-evidence
  (let [n (count ys) s (reduce + ys) ss (reduce + (map #(* % %) ys))]
    (- (* -0.5 n (Math/log (* 2 Math/PI))) (* 0.5 (Math/log (+ 1 n))) (* 0.5 (- ss (/ (* s s) (+ 1 n)))))))

;; small against the posterior's spread: move-reweight with a symmetric
;; backward kernel multiplies the weights by π(x')/π(x) at every barrier, and
;; large steps make the evidence estimate heavy-tailed
(def ^:private step (dist/normal 0.0 0.05))

(def ^:private random-walk-kernel
  ;; K: μ' = μ + u, u ~ N(0, .05); back: u' = −u under the same law
  {:forward (fn [{mu :mu} _]
              (let [u (dist/draw step)]
                {:updates {:mu (+ mu u)} :log-q (dist/logpdf step u) :reverse (- u) :log-jacobian 0.0}))
   :backward (fn [_ u'] (dist/logpdf step u'))})

(deftest move-reweight-keeps-the-posterior-and-the-evidence
  (let [measure (b/run-infer 31 #(smc/smc (fn [] (static-model)) 400
                                          {:anchors #{:mu} :smcp3 random-walk-kernel}))
        [mu sd] (b/w-mean-sd identity (b/weighted-values measure))]
    (is (< (Math/abs (- mu (first truth))) 0.05) (str mu " vs " truth))
    (is (< (Math/abs (- sd (second truth))) 0.04) (str sd))
    (is (< (Math/abs (- (m/log-marginal measure) log-evidence)) 0.3)
        (str (m/log-marginal measure) " vs " log-evidence))))

(defn- posterior-after
  "N(mean, sd) of μ given the observations recorded in `trace`."
  [trace]
  (let [ys' (keep (fn [[a e]] (when (and (vector? a) (= :y (first a))) (:value e)))
                  (:trace/entries trace))
        n (count ys')]
    (dist/normal (/ (reduce + ys') (inc n)) (Math/sqrt (/ 1.0 (inc n))))))

(def ^:private exact-kernel
  ;; K: an independent draw from the exact posterior given the data so far;
  ;; back: the old μ under the same law. Every SMCP3 increment is then 0,
  ;; and after resampling the particles are exact posterior draws.
  {:forward (fn [{mu :mu} trace]
              (let [q (posterior-after trace)
                    mu' (dist/draw q)]
                {:updates {:mu mu'} :log-q (dist/logpdf q mu') :reverse [q mu] :log-jacobian 0.0}))
   :backward (fn [_ [q mu]] (dist/logpdf q mu))})

(deftest an-exact-data-driven-kernel
  (let [measure (b/run-infer 32 #(smc/smc (fn [] (static-model)) 400
                                          {:anchors #{:mu} :smcp3 exact-kernel :resample-threshold 1.0}))
        [mu sd] (b/w-mean-sd identity (b/weighted-values measure))]
    (is (< (Math/abs (- (m/log-marginal measure) log-evidence)) 0.3)
        (str (m/log-marginal measure) " vs " log-evidence))
    (is (< (Math/abs (- mu (first truth))) 0.05))
    (is (< (Math/abs (- sd (second truth))) 0.03))))

;; x_t = x_{t-1} + N(0,1), y_t ~ N(x_t, 1)
(def ^:private walk-ys [0.8 1.9 1.2 3.0 2.5 2.2 3.4])

(defn- random-walk []
  (task (loop [t 0 x (sample (dist/normal 0.0 1.0) :id [:x 0])]
          (observe (dist/normal x 1.0) (nth walk-ys t) :id [:y t])
          (if (= t (dec (count walk-ys)))
            x
            (recur (inc t) (sample (dist/normal x 1.0) :id [:x (inc t)]))))))

(def ^:private kalman
  (loop [[y & more] walk-ys pm 0.0 pv 1.0 ll 0.0 out nil]
    (if-not y
      out
      (let [s (+ pv 1.0) k (/ pv s) mean (+ pm (* k (- y pm))) var (* (- 1.0 k) pv)
            ll (+ ll (dist/logpdf (dist/normal pm (Math/sqrt s)) y))]
        (recur more mean (+ var 1.0) ll [mean var ll])))))

(def ^:private revise-previous
  ;; K: at barrier t, move x_{t-1} (the past) by a symmetric random walk
  {:forward (fn [choices _]
              (let [t (dec (count (filter #(and (vector? %) (= :x (first %))) (keys choices))))]
                (if (pos? t)
                  (let [u (dist/draw step)]
                    {:updates {[:x (dec t)] (+ (get choices [:x (dec t)]) u)}
                     :log-q (dist/logpdf step u) :reverse (- u) :log-jacobian 0.0})
                  {:updates {}})))
   :backward (fn [_ u'] (if (number? u') (dist/logpdf step u') 0.0))})

(deftest a-kernel-may-revise-the-past
  (let [measure (b/run-infer 33 #(smc/smc (fn [] (random-walk)) 2000
                                          {:anchors {:lag 2} :smcp3 revise-previous}))
        [mean var ll] kalman
        [mu sd] (b/w-mean-sd identity (b/weighted-values measure))]
    (is (< (Math/abs (- mu mean)) 0.08) (str mu " vs " mean))
    (is (< (Math/abs (- (* sd sd) var)) 0.08) (str (* sd sd) " vs " var))
    (is (< (Math/abs (- (m/log-marginal measure) ll)) 0.15) (str (m/log-marginal measure) " vs " ll))))

(deftest options-are-checked
  (let [root (spindel/world)
        model static-model
        refusal (fn [opts] (try ((smc/smc model 10 opts) (fn [_]) (fn [_])) nil
                                (catch clojure.lang.ExceptionInfo e (:type (ex-data e)))))]
    (is (= ::smc/smcp3-without-anchors (refusal {:smcp3 random-walk-kernel})))
    (is (= ::smc/smcp3-with-retained (refusal {:anchors :all :smcp3 random-walk-kernel :retained {}})))))

(def ^:private stay-or-walk
  ;; K stays with probability .9, else walks; L stays with probability .5.
  ;; A stay is a move with densities of its own, which weigh too.
  {:forward (fn [{mu :mu} _]
              (if (< (random/uniform01) 0.9)
                {:updates {} :log-q (Math/log 0.9) :reverse :stay}
                (let [u (dist/draw step)]
                  {:updates {:mu (+ mu u)} :log-q (+ (Math/log 0.1) (dist/logpdf step u)) :reverse (- u) :log-jacobian 0.0})))
   :backward (fn [_ u'] (if (= :stay u') (Math/log 0.5) (+ (Math/log 0.5) (dist/logpdf step u'))))})

(deftest a-kernel-that-stays-still-weighs
  ;; L ≠ K makes the estimate noisy (over 12 seeds the log error spread
  ;; from −1.3 to +0.4); ignoring a stay's densities overestimated it by
  ;; about 0.3 per observation, +9 here
  (let [measure (b/run-infer 34 #(smc/smc (fn [] (static-model)) 300 {:anchors #{:mu} :smcp3 stay-or-walk}))]
    (is (< (Math/abs (- (m/log-marginal measure) log-evidence)) 1.5)
        (str (m/log-marginal measure) " vs " log-evidence))))

(deftest an-update-to-an-observed-site-is-refused
  (let [kernel {:forward (fn [_ _] {:updates {[:y 0] 0.0} :log-q 0.0 :reverse nil :log-jacobian 0.0})
                :backward (fn [_ _] 0.0)}]
    (is (thrown-with-msg? Exception #"observed or constrained"
                          (b/run-infer 35 #(smc/smc (fn [] (static-model)) 10 {:anchors :all :smcp3 kernel}))))))

;; --- one shape for moves with auxiliary randomness ---------------------------

(def ^:private random-walk-involution
  ;; the same move as `random-walk-kernel`: u ~ N(0, .05), (μ, u) -> (μ + u, −u)
  {:propose (fn [_] (let [u (dist/draw step)] {:aux u :log-q (dist/logpdf step u)}))
   :log-q (fn [_ u] (dist/logpdf step u))
   :involution (fn [{mu :mu} u] {:choices {:mu (+ mu u)} :aux (- u) :log-jacobian 0.0})})

(deftest an-involutive-move-is-an-smcp3-step-and-an-mcmc-move
  (let [as-map (b/run-infer 31 #(smc/smc (fn [] (static-model)) 400 {:anchors #{:mu} :smcp3 random-walk-kernel}))
        as-pair (b/run-infer 31 #(smc/smc (fn [] (static-model)) 400 {:anchors #{:mu}
                                                                      :smcp3 (pair/from-involution random-walk-involution)}))]
    (is (= (mapv second (m/get-particles as-map)) (mapv second (m/get-particles as-pair)))
        "the pair draws as the map kernel does: the same weights")
    (is (= (mapv (comp m/get-value first) (m/get-particles as-map))
           (mapv (comp m/get-value first) (m/get-particles as-pair)))))
  (let [chains (b/run-infer 32 #(infer/kernel-infer (fn [] (static-model))
                                                    (k/involutive-kernel 3000 (assoc random-walk-involution
                                                                                     :propose (fn [_] (let [u (dist/draw (dist/normal 0.0 0.3))]
                                                                                                        {:aux u :log-q (dist/logpdf (dist/normal 0.0 0.3) u)}))
                                                                                     :log-q (fn [_ u] (dist/logpdf (dist/normal 0.0 0.3) u)))
                                                                         {:samples :all :burn 300})
                                                    2))
        [mu _] (b/w-mean-sd identity (b/weighted-values chains))]
    (is (< (Math/abs (- mu (first truth))) 0.06) (str mu " vs " truth))))

(deftest pairs-are-checked-where-they-are-taken
  (let [refusal (fn [opts] (try (b/run-infer 35 #(smc/smc (fn [] (static-model)) 10 opts)) nil
                                (catch Throwable e (some #(:type (ex-data %)) (take-while some? (iterate ex-cause e))))))]
    (is (= ::pair/invalid-pair (refusal {:anchors #{:mu} :smcp3 {:forward (:forward random-walk-kernel)}}))))
  (is (= (transport/kernel {:id :a} {:id :b} (:forward random-walk-kernel) (:backward random-walk-kernel))
         (transport/kernel {:id :a} {:id :b} (pair/pair (:forward random-walk-kernel) (:backward random-walk-kernel))))
      "a transport kernel takes a pair")
  (is (= ::pair/removed-sites
         (try ((:forward (pair/from-involution (assoc random-walk-involution
                                                      :involution (fn [_ u] {:choices {} :aux u :log-jacobian 0.0
                                                                             :removed #{:mu}}))))
               {:mu 0.0} nil)
              nil
              (catch clojure.lang.ExceptionInfo e (:type (ex-data e)))))))

;; Exact bridge checks. The reverse law scores the state *before* the
;; observation, so the entire incremental weight is constant.
(defn- sensor [error]
  (task (let [x (sample (dist/bernoulli 0.5) :id :x)]
          (observe (dist/bernoulli (if (= x 1) (- 1.0 error) error)) 1 :id :y)
          x)))

(defn- refresh-bit [error]
  (pair/pair
   (fn [{x :x} _]
     (let [q (dist/bernoulli (- 1.0 error)) v (dist/draw q)]
       {:updates {:x v} :log-q (dist/logpdf q v) :reverse x :log-jacobian 0.0}))
   (fn [_ x] (dist/logpdf (dist/bernoulli 0.5) x))))

(defn- run-bridge [model move & [opts]]
  (b/run-infer 333 #(infer/smc-infer model 64 (merge {:anchors :all :smcp3 move :resample-threshold 0.0} opts))))

(defn- constant-mass! [measure expected]
  (is (< (Math/abs (- (m/log-marginal measure) expected)) 1e-10))
  (is (every? #(< (Math/abs (- (second %) expected)) 1e-10) (m/get-particles measure))))

(def ^:private rewrite
  (pair/pair (fn [x _] {:updates x :log-q 0.0 :log-jacobian 0.0}) (constantly 0.0)))

(deftest a-perfect-sensor-is-the-limit-of-a-noisy-one
  (doseq [error [0.1 1e-12 0.0]]
    (constant-mass! (run-bridge #(sensor error) (refresh-bit error)) (Math/log 0.5)))
  (let [ps (m/get-particles (run-bridge #(sensor 0.0) rewrite))]
    (is (= #{0.0 ##-Inf} (set (map second ps))))
    (is (every? (fn [[s w]] (= w (if (= 1 (m/get-value s)) 0.0 ##-Inf))) ps))))

(deftest dead-ancestors-stay-dead
  (let [model (fn [] (task (let [x (sample (dist/bernoulli 0.5) :id :x)]
                             (observe (dist/bernoulli x) 1 :id :y)
                             (observe (dist/bernoulli 0.5) 1 :id :z)
                             x)))
        ps (m/get-particles (run-bridge model rewrite))]
    (is (= #{(Math/log 0.5) ##-Inf} (set (map second ps))))))

(deftest posterior-bridge-has-constant-total-weights
  (let [posterior (fn [n] (dist/normal (/ (reduce + (take n ys)) (inc n))
                                       (Math/sqrt (/ 1.0 (inc n)))))
        move (pair/pair
              (fn [{mu :mu} t]
                (let [n (count (filter #(get-in % [:note :observed?]) (vals (:trace/entries t))))
                      q (posterior n) v (dist/draw q)]
                  {:updates {:mu v} :log-q (dist/logpdf q v) :reverse [(dec n) mu] :log-jacobian 0.0}))
              (fn [_ [n mu]] (dist/logpdf (posterior n) mu)))]
    (constant-mass! (run-bridge static-model move) log-evidence)
    (is (< (Math/abs (- (m/log-marginal (run-bridge static-model move {:resample-threshold 2.0}))
                        log-evidence)) 1e-10))))

(deftest score-the-actual-provisional-draw-even-outside-model-support
  ;; q draws either bit, while p puts all mass on 1. K maps the bit to 1
  ;; and sends the original draw to L. The factor precedes the replay.
  (let [model (fn [] (task (factor (Math/log 0.25))
                           (let [x (sample (dist/bernoulli 1.0) :id :x :proposal (dist/bernoulli 0.5))]
                             (factor (if (= x 1) 0.0 ##-Inf) :barrier true)
                             x)))]
    (constant-mass! (run-bridge model (refresh-bit 0.0)) (Math/log 0.25))))

(defn- refusal? [reason f]
  (try (f) false
       (catch Throwable error
         (boolean (some #(= reason (:type (ex-data %))) (take-while some? (iterate ex-cause error)))))))

(deftest replay-must-use-the-target-policy
  (let [base (itrace/policy {:temperature 0.0})
        model #(sensor 0.1)]
    (constant-mass! (run-bridge model rewrite {:policy base}) 0.0)
    (doseq [opaque [(fn [s old] (base s old)) (with-meta (fn [s old] (base s old)) (meta base))]]
      (is (refusal? ::smc/opaque-policy #(run-bridge model rewrite {:policy opaque}))))))

(deftest malformed-moves-must-not-turn-into-stays
  (doseq [[reason result] [[::smc/invalid-proposal {:log-q 1.0 :log-jacobian 0.0}]
                           [::smc/invalid-proposal {:updates nil}]
                           [::smc/invalid-proposal {:updates {} :log-q ##-Inf}]
                           [::smc/invalid-proposal {:updates {:x 1} :log-q 0.0 :log-jacobian ##NaN}]
                           [::smc/invalid-proposal {:updates {:x 1} :log-jacobian 0.0}]
                           [::smc/unapplied-update {:updates {:x 1 :typo 1} :log-q 0.0 :log-jacobian 0.0}]]]
    (is (refusal? reason (fn [] (run-bridge #(sensor 0.1) (assoc rewrite :forward (constantly result))))))))

(defn- normal-model []
  (task (let [x (sample (dist/normal 0.0 1.0) :id :x)]
          (observe (dist/normal x 1.0) 1.0 :id :y)
          x)))

(deftest automatic-scores-and-affine-jacobians-match-gen
  ;; Two ways to map a standard normal to the exact posterior N(1/2,1/2).
  (let [sd (Math/sqrt 0.5)
        independent (pair/program
                     (fn [draw {x :x} _]
                       {:updates {:x (draw :v (dist/normal 0.5 sd))}
                        :reverse {:old x} :log-jacobian 0.0})
                     (fn [draw {v :x}]
                       {:updates {:x (draw :old (dist/normal 0.0 1.0))} :reverse {:v v}})
                     {:check? true})]
    (doseq [k [independent (pair/affine [:x] [[sd]] [0.5])]]
      (constant-mass! (run-bridge normal-model k) (dist/logpdf (dist/normal 0.0 (Math/sqrt 2.0)) 1.0))))
  (let [k (pair/affine [:x :y] [[0 2] [3 0]] [1 -1])
        result ((:forward k) {:x 2 :y 3} nil)]
    (is (= {:x 7 :y 5} (:updates result)))
    (is (< (Math/abs (- (Math/log 6.0) (:log-jacobian result))) 1e-10)))
  (is (refusal? ::pair/invalid-affine #(pair/affine [:x] [[0]] [0])))
  (is (refusal? ::pair/invalid-affine #(run-bridge (fn [] (sensor 0.1)) (pair/affine [:x] [[2]] [0])))))

(deftest backward-program-must-consume-every-draw-and-invert-when-checked
  (let [forward (fn [draw {x :x} _]
                  {:updates {:x (draw :v (dist/bernoulli 0.9))}
                   :reverse {:old x} :log-jacobian 0.0})
        model #(sensor 0.1)
        check (fn [backward] (run-bridge model (pair/program forward backward {:check? true})))]
    (is (refusal? ::pair/invalid-auxiliary #(check (fn [_ _] nil))))
    (is (refusal? ::pair/invalid-auxiliary #(check (fn [draw _] (draw :missing (dist/bernoulli 0.5))))))
    (is (refusal? ::pair/invalid-auxiliary #(check (fn [draw _] (dotimes [_ 2] (draw :old (dist/bernoulli 0.5)))))))
    (is (refusal? ::pair/round-trip #(check (fn [draw {v :x}]
                                              {:updates {:x (- 1 (draw :old (dist/bernoulli 0.5)))} :reverse {:v v}}))))
    (is (refusal? ::pair/round-trip #(check (fn [draw {v :x}]
                                              {:updates {:x (draw :old (dist/bernoulli 0.5))} :reverse {:v (- 1 v)}}))))))

(deftest joint-proposal-over-two-provisional-latents
  ;; Initially x~Bern(.3), z|x~Bern(.8 or .2), y|z~Bern(.9 or .1).
  ;; P(y=1) = .3*.74 + .7*.26. L restores BOTH provisional draws.
  (let [model (fn [] (task (let [x (sample (dist/bernoulli 0.3) :id :x)
                                 z (sample (dist/bernoulli (if (= x 1) 0.8 0.2)) :id :z)]
                             (observe (dist/bernoulli (if (= z 1) 0.9 0.1)) 1 :id :y)
                             [x z])))
        move (pair/program
              (fn [draw old _]
                (let [x (draw :x (dist/bernoulli (/ 0.222 0.404)))
                      z (draw :z (dist/bernoulli (if (= x 1) (/ 0.72 0.74) (/ 0.18 0.26))))]
                  {:updates {:x x :z z} :reverse old :log-jacobian 0.0}))
              (fn [draw next]
                (let [x (draw :x (dist/bernoulli 0.3))
                      z (draw :z (dist/bernoulli (if (= x 1) 0.8 0.2)))]
                  {:updates {:x x :z z} :reverse next}))
              {:check? true})]
    (constant-mass! (run-bridge model move) (Math/log 0.404))))

(deftest a-branch-change-scores-fresh-and-discarded-draws
  ;; Flipping x either creates a fresh z or drops an existing z. In both
  ;; directions the internal proposal and the conditional prior cancel.
  (let [model (fn [] (task (let [x (sample (dist/bernoulli 0.5) :id :x)]
                             (when (= x 1) (sample (dist/bernoulli 0.83) :id :z))
                             (observe (dist/bernoulli 0.5) 1 :id :y)
                             x)))
        move (pair/pair (fn [{x :x} _] {:updates {:x (- 1 x)} :log-q 0.0 :log-jacobian 0.0})
                        (constantly 0.0))]
    (constant-mass! (run-bridge model move) (Math/log 0.5))))

(deftest second-step-carries-unequal-weights-and-scores-only-new-proposals
  ;; First posterior P(x=1 | y=1) = .5, with unequal particle weights.
  ;; The second observation identifies z exactly. K repairs z, L recovers
  ;; its provisional value under q. The earlier weight must be paid once.
  (let [model (fn [] (task (let [x (sample (dist/bernoulli 0.3) :id :x)]
                             (observe (dist/bernoulli (if (= x 1) 0.7 0.3)) 1 :id :y)
                             (let [z (sample (dist/bernoulli 0.2) :proposal (dist/bernoulli 0.8) :id :z)]
                               (observe (dist/bernoulli z) 1 :id :w)
                               x))))
        move (pair/pair (fn [choices _]
                          (if (contains? choices :z)
                            {:updates {:z 1} :log-q 0.0 :reverse (:z choices) :log-jacobian 0.0}
                            {:updates {}}))
                        (fn [_ z] (if (nil? z) 0.0 (dist/logpdf (dist/bernoulli 0.8) z))))
        ps (m/get-particles (run-bridge model move))]
    (is (= #{0 1} (set (map (comp m/get-value first) ps))))
    (doseq [[s w] ps]
      (is (< (Math/abs (- w (Math/log (* 0.2 (if (= 1 (m/get-value s)) 0.7 0.3))))) 1e-10)))))
