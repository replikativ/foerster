(ns org.replikativ.foerster.reversible-jump-test
  "Reversible jump by involutive MCMC: one component or two, against the
  exact posterior over the number of components.

    k ~ uniform{1, 2};  k = 1: μ ~ N(0, 1), y ~ N(μ, 1)
                        k = 2: μ₁, μ₂ ~ N(0, 1), y ~ N(μ₁ + μ₂, 1)
  so y | k=1 ~ N(0, √2), y | k=2 ~ N(0, √3). Split: μ₁ = μ/2 + u,
  μ₂ = μ/2 − u with u ~ N(0, 1); merge: μ = μ₁ + μ₂, u = (μ₁ − μ₂)/2; the
  Jacobian of the split is 1 (|det [[½ 1] [½ −1]]| = 1), and of the merge
  its inverse."
  (:require [org.replikativ.foerster.runtime.async :as async]
            [clojure.test :refer [deftest is]]
            [org.replikativ.foerster.proposal :as proposal]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.effects :refer [observe sample]]
            [org.replikativ.foerster.runtime.gfi :as gfi]
            [org.replikativ.foerster.moves.involutive :as involutive]
            [org.replikativ.foerster.random :as random]
            [org.replikativ.foerster.runtime.trace :as itrace]
            [org.replikativ.spindel.core :as spindel :refer [task]]))

(def ^:private y 2.5)

(defn- model []
  (task
   (let [k (sample (dist/uniform-discrete 1 3) :id :k)]
     (if (= k 1)
       (observe (dist/normal (sample (dist/normal 0.0 1.0) :id :mu) 1.0) y :id :y)
       (observe (dist/normal (+ (sample (dist/normal 0.0 1.0) :id [:mu 1])
                                (sample (dist/normal 0.0 1.0) :id [:mu 2]))
                             1.0)
                y :id :y))
     k)))

(def ^:private split-merge
  {:propose (fn [x] (if (= 1 (:k x))
                      (let [u (dist/draw (dist/normal 0.0 1.0))] {:aux u :log-q (dist/logpdf (dist/normal 0.0 1.0) u)})
                      {:aux nil :log-q 0.0}))
   :log-q (fn [x u] (if (= 1 (:k x)) (dist/logpdf (dist/normal 0.0 1.0) u) 0.0))
   :involution (fn [x u]
                 (if (= 1 (:k x))
                   {:choices {:k 2 [:mu 1] (+ (/ (:mu x) 2) u) [:mu 2] (- (/ (:mu x) 2) u)}
                    :aux nil :log-jacobian 0.0 :removed #{:mu}}
                   (let [m1 (get x [:mu 1]) m2 (get x [:mu 2])]
                     {:choices {:k 1 :mu (+ m1 m2)}
                      :aux (/ (- m1 m2) 2) :log-jacobian 0.0 :removed #{[:mu 1] [:mu 2]}})))})

(defn- await* [op]
  (let [p (promise)] ((async/op-of op) #(deliver p %) #(deliver p %))
       (let [v (deref p 60000 ::timeout)] (if (instance? Throwable v) (throw v) v))))

(deftest split-and-merge-reach-the-model-posterior
  (random/set-seed! 131)
  (let [root (spindel/world)
        exact (let [l1 (Math/exp (dist/logpdf (dist/normal 0.0 (Math/sqrt 2.0)) y))
                    l2 (Math/exp (dist/logpdf (dist/normal 0.0 (Math/sqrt 3.0)) y))]
                (/ l2 (+ l1 l2)))]
    (try
      (spindel/with-world root
        (let [t0 (:trace (await* (gfi/generate (fn [] (model)) {:k 1 :mu 0.0})))
              n 6000 burn 500
              ks (loop [i 0 t t0 out [] jumps 0]
                   (if (= i n)
                     (do (is (< 300 jumps) (str jumps " jumps")) out)
                     (let [{t1 :trace jumped? :accepted?} (await* (involutive/step t split-merge))
                           ;; and a within-model move of every continuous site
                           {t2 :trace} (await* (itrace/mh-chain t1 2 {:propose (proposal/random-walk 0.8)}))]
                       (recur (inc i) t2 (if (>= i burn) (conj out (:trace/result t2)) out)
                              (if jumped? (inc jumps) jumps)))))
              p2 (/ (count (filter #(= 2 %) ks)) (double (count ks)))]
          (is (< (Math/abs (- p2 exact)) 0.04) (str "P(k = 2) " p2 " vs " exact))))
      (finally (spindel/release-world! root)))))

;; A birth that installs nil: k ~ Bernoulli(½), and with k = 1 a site c over
;; {nil 0.8, :a 0.2}. The birth proposes c from {nil 0.3, :a 0.7}; a new
;; site whose proposed value is nil must still be installed, not redrawn.

(def ^:private c-prior (dist/categorical {nil 0.8 :a 0.2}))
(def ^:private c-proposal (dist/categorical {nil 0.3 :a 0.7}))

(defn- nil-model []
  (task
   (let [k (sample (dist/bernoulli 0.5) :id :k)]
     [k (when (= 1 k) (sample c-prior :id :c))])))

(def ^:private birth-death
  {:propose (fn [x] (if (= 0 (:k x))
                      (let [u (dist/draw c-proposal)] {:aux u :log-q (dist/logpdf c-proposal u)})
                      {:aux nil :log-q 0.0}))
   :log-q (fn [x u] (if (= 0 (:k x)) (dist/logpdf c-proposal u) 0.0))
   :involution (fn [x u]
                 (if (= 0 (:k x))
                   {:choices {:k 1 :c u} :aux nil :log-jacobian 0.0}
                   {:choices {:k 0} :aux (:c x) :log-jacobian 0.0 :removed #{:c}}))})

(deftest a-birth-installs-a-nil-choice
  (random/set-seed! 17)
  (let [root (spindel/world)]
    (try
      (spindel/with-world root
        (let [t0 (:trace (await* (gfi/generate (fn [] (nil-model)) {:k 0})))
              results (loop [i 0 t t0 out []]
                        (if (= i 8000)
                          out
                          (let [{t' :trace} (await* (involutive/step t birth-death))]
                            (recur (inc i) t' (conj out (:trace/result t'))))))
              born (filter #(= 1 (first %)) results)
              p-nil (/ (count (filter #(nil? (second %)) born)) (double (count born)))]
          (is (< (Math/abs (- (/ (count born) 8000.0) 0.5)) 0.04) (str "P(k = 1) " (/ (count born) 8000.0)))
          (is (< (Math/abs (- p-nil 0.8)) 0.04) (str "P(c = nil | k = 1) " p-nil))))
      (finally (spindel/release-world! root)))))

(deftest proposal-view-follows-accepted-choice-edits
  (let [root (spindel/world)
        initialized (atom 0)
        proposed (atom [])
        edits (atom [])
        state {:init (fn [choices] (swap! initialized inc) choices)
               :update (fn [before after {:keys [added removed changed] :as edit}]
                         (swap! edits conj edit)
                         (let [next (into (into (apply dissoc before removed) added) changed)]
                           (is (= after next))
                           next))}
        move (assoc birth-death :proposal-state state
                    :propose (fn [view] (swap! proposed conj view) {:aux nil :log-q 0.0})
                    :log-q (fn [_ _] 0.0))
        plain (assoc birth-death :propose (constantly {:aux nil :log-q 0.0}) :log-q (fn [_ _] 0.0))
        step (fn [t move accept?]
               (with-redefs [involutive/accept? (fn [_ _] accept?)]
                 (:trace (await* (involutive/step t move)))))]
    (try
      (spindel/with-world root
        (let [t0 (:trace (await* (gfi/generate nil-model {:k 0})))
              rejected (step t0 move false)
              accepted (step rejected move true)
              removed (step accepted move true)]
          (is (= 1 @initialized))
          (is (= [{:k 0} {:k 0} {:k 1 :c nil}] @proposed))
          (is (= [{:added {:c nil} :changed {:k 1} :removed #{}}
                  {:added {:c nil} :changed {:k 1} :removed #{}}
                  {:added {} :changed {:k 0} :removed #{:c}}] @edits))
          (is (= {:k 0} (itrace/choices removed)))
          (let [other (step removed plain true)
                next (step other move true)]
            (is (= {:k 1 :c nil} (peek @proposed)))
            (is (= {:k 0} (itrace/choices next)))
            (is (= 2 @initialized))
            (await* (gfi/close! next)))))
      (finally (spindel/release-world! root)))))
