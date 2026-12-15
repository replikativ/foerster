(ns org.replikativ.foerster.tracked-test
  "Tracked regions (`foerster.tracked`): sites recorded in
  computations, moved by re-running the computations that hold them.

  A cheap move is checked against the same proposal made by a replay,
  against the model run from scratch at the moved choices, and against
  the same model written with savepoints only (flat). Its weight
  bookkeeping, retraction, fallbacks, refusals, engine counts and lineage
  are checked on their own."
  (:require [clojure.test :refer [deftest is testing use-fixtures]]
            [org.replikativ.foerster.benchmark-test :as b]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.diagnostics :as d]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.effects :refer [observe sample factor]]
            [org.replikativ.foerster.random :as random]
            [org.replikativ.foerster.runtime.async :as async]
            [org.replikativ.foerster.tracked :as tracked :refer [tracked tracked-model]]
            [org.replikativ.foerster.runtime.trace :as itrace]
            [org.replikativ.spindel.core :as spindel :refer [task]]
            [org.replikativ.spindel.incremental.deltaable :as deltaable]
            [org.replikativ.spindel.incremental.interval :as iv]
            [org.replikativ.spindel.savepoint :as sp]))

(use-fixtures :once (fn [f]
                      (reset! tracked/check-repeat-safety true)
                      (try (f) (finally (reset! tracked/check-repeat-safety false)))))

;; -----------------------------------------------------------------------------
;; Harness
;; -----------------------------------------------------------------------------

(defn- await-cps [operation]
  (let [result (promise)]
    ((async/op-of operation) #(deliver result [:ok %]) #(deliver result [:error %]))
    (let [outcome (deref result 60000 ::timeout)]
      (when (= ::timeout outcome)
        (throw (ex-info "CPS operation timed out" {})))
      (if (= :ok (first outcome)) (second outcome) (throw (second outcome))))))

(defmacro ^:private with-session [[session] & body]
  `(let [root# (spindel/world)
         ~session (sp/open! root# {:seed (random/fresh-seed)})]
     (try
       ~@body
       (finally
         (await-cps (sp/close-op ~session))
         (spindel/release-world! root#)))))

(defn- run [session model policy]
  (await-cps (itrace/run session model policy {:anchor? itrace/anchor?})))

(defn- fresh
  "What the model computes run from scratch under `policy`."
  [model policy]
  (with-session [s]
    (let [t (run s model policy)]
      {:error (:trace/error t)
       :result (:trace/result t)
       :log-joint (itrace/log-joint t)
       :addresses (set (map :address (itrace/entries t)))})))

(defn- set-move [a v]
  (itrace/policy {:keep? true
                  :draw (itrace/targeted #{a} (fn [_ _] {:value v :symmetric? true}))}))

(defn- flip-move [a]
  (itrace/policy {:keep? true
                  :draw (itrace/targeted #{a} (fn [_ old] {:value (not (:value old)) :symmetric? true}))}))

(defn- move [t a policy & [opts]]
  (await-cps (itrace/reexecute t #{a} policy (merge {:seed [::move a]} opts))))

(defn- cheap? [t] (contains? t ::itrace/changed))

(defn- runs [t] (:runs (tracked/ledger (:trace/world t))))

(defn- close? [a b] (or (= a b) (< (Math/abs (- (double a) (double b))) 1e-9)))

(defn- entries-by-address [t]
  (into {} (map (juxt :address identity)) (itrace/entries t)))

(defn- same-entries? [t1 t2]
  (let [a (entries-by-address t1) b (entries-by-address t2)]
    (and (= (set (keys a)) (set (keys b)))
         (every? (fn [[k e]]
                   (let [f (get b k)]
                     (and (= (:value e) (:value f))
                          (close? (:log-prob (:note e)) (:log-prob (:note f))))))
                 a))))

(defn- caused-by? [type e]
  (boolean (some #(= type (:type (ex-data %))) (take-while some? (iterate ex-cause e)))))

;; -----------------------------------------------------------------------------
;; Models
;; -----------------------------------------------------------------------------

(def ^:private points [1.2 -0.4 0.9 2.1 -1.3])

(defn- mixture []
  (tracked-model [w (sample (dist/beta 2.0 2.0) :id :w)]
                 (let [zs (tracked/keyed [i (range (count points)) :key identity]
                                         (let [z (sample (dist/flip w) :id [:z i])]
                                           (observe (dist/normal (if z 1.0 -1.0) 1.0) (nth points i) :id [:x i])
                                           z))]
                   [w (count (filter true? zs))])))

(defn- mixture-flat []
  (task
   (let [w (sample (dist/beta 2.0 2.0) :id :w)]
     (loop [i 0 n 0]
       (if (< i (count points))
         (let [z (sample (dist/flip w) :id [:z i])]
           (observe (dist/normal (if z 1.0 -1.0) 1.0) (nth points i) :id [:x i])
           (recur (inc i) (if z (inc n) n)))
         [w n])))))

(deftest keyed-iterates-the-value-of-what-it-is-given
  ;; a collection, an interval's current value, a deltaable collection's value
  (is (= [0 1 2] (tracked/items (range 3))))
  (is (= [] (tracked/items nil)))
  (is (= [1 2] (tracked/items (iv/interval [0] [1 2] nil))))
  (is (= #{1 2} (set (tracked/items (iv/interval nil (deltaable/deltaable-set #{1 2}) nil)))))
  (is (= [1 2] (tracked/items (deltaable/deltaable-vector [1 2]))))
  (is (= #{1 2} (set (tracked/items (deltaable/deltaable-set #{1 2})))))
  (is (= {:a 1} (into {} (tracked/items (deltaable/deltaable-map {:a 1}))))))

(defn- branching []
  ;; each item samples one of two sites, by its indicator
  (tracked-model [mu (sample (dist/normal 0.0 1.0) :id :mu)]
                 (tracked/keyed [i (range 3) :key identity]
                                (let [z (sample (dist/flip 0.5) :id [:z i])
                                      v (if z
                                          (sample (dist/normal mu 1.0) :id [:a i])
                                          (sample (dist/normal 5.0 1.0) :id [:b i]))]
                                  (observe (dist/normal v 1.0) 0.5 :id [:y i])
                                  z))))

(defn- impossible
  "Item 0 with z true observes 2.0 under Uniform(0,1): density zero."
  []
  (tracked-model []
                 (tracked/keyed [i (range 3) :key identity]
                                (let [z (sample (dist/flip 0.5) :id [:z i])]
                                  (observe (dist/uniform 0.0 1.0) (if (and z (zero? i)) 2.0 0.5) :id [:y i])
                                  (observe (dist/normal (if z 1.0 0.0) 1.0) 0.3 :id [:o i])
                                  z))))

(defn- counted
  "The number of items is a choice in the root."
  []
  (tracked-model []
                 (let [k (sample (dist/uniform-discrete 1 4) :id :k)]
                   (count (tracked/keyed [i (range k) :key identity]
                                         (sample (dist/normal 0.0 1.0) :id [:v i]))))))

;; -----------------------------------------------------------------------------
;; Cheap moves against replay, from-scratch and flat
;; -----------------------------------------------------------------------------

(deftest a-cheap-move-is-the-replayed-move
  (random/set-seed! 3)
  (with-session [s]
    (let [t (run s mixture (itrace/policy))
          score (itrace/tempered-score 1.0)]
      (is (nil? (:trace/error t)))
      (is (= (* 2 (count points)) (count (filter #(vector? (:address %)) (itrace/entries t)))))
      (doseq [i [0 2 4]]
        (testing (str "flip point " i)
          (let [a [:z i]
                cheap (move t a (flip-move a))
                replayed (move t a (flip-move a) {::itrace/replay? true})]
            (is (cheap? cheap))
            (is (not (cheap? replayed)))
            (is (= (not (get-in t [:trace/entries a :value])) (get-in cheap [:trace/entries a :value])))
            (is (same-entries? cheap replayed))
            (is (= (:trace/result cheap) (:trace/result replayed)))
            (is (close? (itrace/log-weight cheap) (itrace/log-weight replayed)))
            (is (close? (itrace/mh-log-ratio t cheap (constantly 0.0) nil score (::itrace/changed cheap))
                        (itrace/mh-log-ratio t replayed (constantly 0.0) (::itrace/restart replayed) score)))
            (testing "the changed addresses are all a full comparison needs"
              (is (close? (itrace/mh-log-ratio t cheap (constantly 0.0) nil score (::itrace/changed cheap))
                          (itrace/mh-log-ratio t cheap (constantly 0.0)))))
            (testing "from scratch, and as the flat model, at the moved choices"
              (let [scratch (fresh mixture (itrace/policy {:constraints (itrace/choices cheap)}))
                    flat (fresh mixture-flat (itrace/policy {:constraints (itrace/choices cheap)}))]
                (is (close? (:log-joint scratch) (itrace/log-joint cheap)))
                (is (close? (:log-joint flat) (itrace/log-joint cheap)))
                (is (= (:result scratch) (:result flat) (:trace/result cheap)))
                (is (= (:addresses scratch) (set (map :address (itrace/entries cheap)))))))
            (testing "engine counts: the point's item runs once, the root at most once"
              (let [before (runs t) after (runs cheap)]
                (is (= (inc (:item before)) (:item after)))
                (is (<= (:root before) (:root after) (inc (:root before))))))
            (testing "the latent index is patched"
              (is (= (set (itrace/latent-addresses cheap)) (set (:addresses (itrace/latent-index cheap))))))))))))

(deftest a-move-on-a-task-site-replays-through-the-region
  (random/set-seed! 4)
  (with-session [s]
    (let [t (run s mixture (itrace/policy))
          t' (move t :w (set-move :w 0.3))
          scratch (fresh mixture (itrace/policy {:constraints (itrace/choices t')}))]
      (is (not (cheap? t')))
      (is (= 0.3 (get-in t' [:trace/entries :w :value])))
      (is (= (dissoc (itrace/choices t) :w) (dissoc (itrace/choices t') :w)) "every key kept its choice")
      (is (close? (:log-joint scratch) (itrace/log-joint t')))
      (is (= (:result scratch) (:trace/result t')))
      (testing "the rebuilt region takes cheap moves again"
        (is (cheap? (move t' [:z 1] (flip-move [:z 1]))))))))

(deftest a-cheap-move-chain-equals-replays-step-by-step
  (random/set-seed! 5)
  (with-session [s]
    (let [t (run s mixture (itrace/policy))]
      (loop [t t i 0]
        (when (< i 8)
          (let [a [:z (mod (* 3 i) (count points))]
                cheap (move t a (flip-move a))
                replayed (move t a (flip-move a) {::itrace/replay? true})]
            (is (cheap? cheap))
            (is (same-entries? cheap replayed))
            (is (close? (itrace/log-weight cheap) (itrace/log-weight replayed)))
            (recur cheap (inc i))))))))

(deftest gibbs-on-a-tracked-site-matches-the-replayed-gibbs
  (random/set-seed! 6)
  (with-session [s]
    (let [t (run s mixture (itrace/policy))
          cheap (await-cps (itrace/update-gibbs t [:z 2] {:iteration 1 :keep-old? true}))
          replayed (await-cps (itrace/update-gibbs t [:z 2] {:iteration 1 :keep-old? true ::itrace/replay? true}))]
      (is (= (keys (:log-weights cheap)) (keys (:log-weights replayed))))
      (doseq [[v w] (:log-weights cheap)]
        (is (close? w (get (:log-weights replayed) v)))))))

;; -----------------------------------------------------------------------------
;; Weight, retraction, key sets
;; -----------------------------------------------------------------------------

(deftest the-weight-takes-minus-infinity-in-and-out
  (random/set-seed! 7)
  (with-session [s]
    (let [t (run s impossible (itrace/policy))
          a [:z 0]
          off (move t a (set-move a false))
          on (move off a (set-move a true))
          back (move on a (set-move a false))
          expected (fn [t] (transduce (comp (filter (comp :observed? :note)) (map (comp :log-prob :note))) + 0.0
                                      (itrace/entries t)))]
      (is (every? cheap? [off on]) "into -Inf: cheap")
      (is (not (cheap? back)) "out of -Inf: a replay, which rejects every move from there")
      (is (close? (expected off) (itrace/log-weight off)))
      (is (= ##-Inf (itrace/log-weight on)))
      (is (close? (itrace/log-weight off) (itrace/log-weight back)) "the -Inf left without NaN")
      (is (close? (expected back) (itrace/log-weight back))))))

(deftest a-branch-site-an-item-no-longer-reaches-is-retracted
  (random/set-seed! 8)
  (with-session [s]
    (let [t (run s branching (itrace/policy))
          a [:z 1]
          was (get-in t [:trace/entries a :value])
          [gone came] (if was [[:a 1] [:b 1]] [[:b 1] [:a 1]])
          t' (move t a (flip-move a))
          scratch (fresh branching (itrace/policy {:constraints (itrace/choices t')}))]
      (is (cheap? t'))
      (is (contains? (:trace/entries t) gone))
      (is (not (contains? (:trace/entries t') gone)))
      (is (contains? (:trace/entries t') came))
      (is (contains? (::itrace/changed t') gone))
      (is (not (some #{gone} (:trace/order t'))))
      (is (= (:addresses scratch) (set (map :address (itrace/entries t')))))
      (is (close? (:log-joint scratch) (itrace/log-joint t')))
      (is (= (set (itrace/latent-addresses t')) (set (:addresses (itrace/latent-index t'))))))))

(deftest a-move-that-changes-a-key-set-is-replayed
  (random/set-seed! 9)
  (with-session [s]
    (let [t (run s counted (itrace/policy))
          k (get-in t [:trace/entries :k :value])
          k' (if (= 3 k) 1 3)
          t' (move t :k (set-move :k k'))
          scratch (fresh counted (itrace/policy {:constraints (itrace/choices t')}))]
      (is (not (cheap? t')) "aborted and replayed")
      (is (= k' (:trace/result t')))
      (is (= (:addresses scratch) (set (map :address (itrace/entries t')))))
      (is (close? (:log-joint scratch) (itrace/log-joint t'))))))

;; -----------------------------------------------------------------------------
;; Fallbacks and refusals
;; -----------------------------------------------------------------------------

(defn- post-processed []
  ;; the task changes the region's value: no cheap moves
  (task (let [w (sample (dist/beta 2.0 2.0) :id :w)
              n (tracked (count (filter true? (tracked/keyed [i (range 3) :key identity]
                                                             (sample (dist/flip w) :id [:z i])))))]
          (* 10 n))))

(deftest a-region-whose-value-the-task-changes-replays
  (random/set-seed! 10)
  (with-session [s]
    (let [t (run s post-processed (itrace/policy))
          t' (move t [:z 0] (flip-move [:z 0]))]
      (is (not (cheap? t')))
      (is (= (* 10 (count (filter true? (map #(get-in t' [:trace/entries [:z %] :value]) (range 3)))))
             (:trace/result t'))))))

(deftest misplaced-sites-are-refused
  (testing "a site in a plain spin inside an item"
    (with-session [s]
      (let [t (run s (fn [] (tracked-model []
                                           (tracked/keyed [i (range 2) :key identity]
                                                          (spindel/await (spindel/spin (sample (dist/normal 0.0 1.0) :id [:a i]))))))
                   (itrace/policy))]
        (is (caused-by? ::tracked/site-under-tracked (:trace/error t))))))
  (testing "keyed outside a tracked region"
    (with-session [s]
      (let [t (run s (fn [] (task (tracked/keyed [i (range 2) :key identity] i))) (itrace/policy))]
        (is (caused-by? ::tracked/keyed-outside-tracked (:trace/error t))))))
  (testing "a barrier factor in a tracked region"
    (with-session [s]
      (let [t (run s (fn [] (tracked-model [] (tracked/keyed [i (range 2) :key identity] (factor -1.0 :barrier true))))
                   (itrace/policy))]
        (is (caused-by? ::tracked/barrier-in-tracked (:trace/error t))))))
  (testing "one address in two items"
    (with-session [s]
      (let [t (run s (fn [] (tracked-model [] (tracked/keyed [i (range 2) :key identity] (sample (dist/normal 0.0 1.0) :id :same))))
                   (itrace/policy))]
        (is (caused-by? ::tracked/duplicate-address (:trace/error t)))))))

(deftest a-body-that-writes-world-state-is-caught-by-the-debug-check
  (random/set-seed! 11)
  (with-session [s]
    (let [t (run s (fn [] (tracked-model []
                                         (tracked/keyed [i (range 2) :key identity]
                                                        (spindel/swap-world! (spindel/current-world) update :writes (fnil inc 0))
                                                        (sample (dist/flip 0.5) :id [:z i]))))
                 (itrace/policy))]
      (is (nil? (:trace/error t)))
      (is (caused-by? ::tracked/not-repeat-safe
                      (try (move t [:z 0] (flip-move [:z 0])) nil (catch Exception e e)))))))

(deftest outside-inference-a-tracked-model-simulates
  (let [w (spindel/world)]
    (try
      (let [[p n] (spindel/with-world w (spindel/value (mixture) 20000 ::timeout))]
        (is (< 0.0 p 1.0))
        (is (<= 0 n (count points))))
      (finally (spindel/release-world! w)))))

;; -----------------------------------------------------------------------------
;; Drivers
;; -----------------------------------------------------------------------------

(def ^:private ps [0.2 0.5 0.8])
(def ^:private few [1.2 -0.4 0.9])

(defn- discrete-keyed []
  (tracked-model [j (sample (dist/discrete [1.0 1.0 1.0]) :id :j)]
                 (let [p (nth ps j)]
                   (tracked/keyed [i (range (count few)) :key identity]
                                  (let [z (sample (dist/flip p) :id [:z i])]
                                    (observe (dist/normal (if z 1.0 -1.0) 1.0) (nth few i) :id [:x i])
                                    z))
                   p)))

(defn- discrete-flat []
  (task
   (let [j (sample (dist/discrete [1.0 1.0 1.0]) :id :j)
         p (nth ps j)]
     (loop [i 0]
       (when (< i (count few))
         (let [z (sample (dist/flip p) :id [:z i])]
           (observe (dist/normal (if z 1.0 -1.0) 1.0) (nth few i) :id [:x i])
           (recur (inc i)))))
     p)))

(deftest every-driver-recovers-the-posterior-of-a-keyed-model
  (let [exact (:mean (d/summary (b/run-infer 30 #(infer/infer discrete-flat {:method :enumerate})) identity))]
    (doseq [[method opts tolerance]
            [[:importance {:particles 4000} 0.03]
             [:smc {:particles 4000} 0.03]
             [:mh {:iterations 4000 :chains 2 :burn 500} 0.05]
             [:pgibbs {:particles 10 :iterations 1500} 0.05]]]
      (testing (name method)
        (let [{:keys [mean]} (d/summary (b/run-infer 31 #(infer/infer discrete-keyed (assoc opts :method method)))
                                        identity)]
          (is (< (Math/abs (- mean exact)) tolerance) (str method " " mean " vs " exact)))))
    (testing "enumeration decides its own sites and cannot run a tracked region"
      (is (caused-by? ::tracked/no-controller
                      (try (b/run-infer 32 #(infer/infer discrete-keyed {:method :enumerate})) nil
                           (catch Exception e e)))))))

;; -----------------------------------------------------------------------------
;; Determinism and lineage
;; -----------------------------------------------------------------------------

(defn- point-select [t iteration]
  {:targets #{[:z (random/pick-uniformly (vec (range (count points))))]}
   :log-selection (constantly 0.0)})

(defn- chain-values [seed n]
  (random/set-seed! seed)
  (with-session [s]
    (let [t (run s mixture (itrace/policy))
          seen (atom [])]
      (await-cps (itrace/mh-chain t n {:select point-select :first-iteration 0
                                       :on-step (fn [{t :trace}] (swap! seen conj (itrace/choices t)))}))
      @seen)))

(deftest a-seeded-chain-repeats
  (is (= (chain-values 12 20) (chain-values 12 20))))

(deftest a-long-chain-keeps-its-lineage-bounded
  (random/set-seed! 13)
  (with-session [s]
    (let [t (run s mixture (itrace/policy))
          times (atom [])
          cheap-steps (atom 0)
          last-t (atom 0)
          {final :trace} (await-cps
                          (itrace/mh-chain t 10000
                                           {:select point-select :first-iteration 0
                                            :on-step (fn [{t :trace}]
                                                       (let [now (System/nanoTime)]
                                                         (when (pos? @last-t) (swap! times conj (- now @last-t)))
                                                         (reset! last-t now))
                                                       (when (cheap? t) (swap! cheap-steps inc)))}))
          median (fn [xs] (nth (vec (sort xs)) (quot (count xs) 2)))
          early (median (subvec @times 500 1500))
          late (median (subvec @times (- (count @times) 1000)))]
      (is (<= (:depth (tracked/ledger (:trace/world final)) 0) itrace/rebuild-every))
      (is (< 2000 @cheap-steps) "most accepted traces come from cheap moves")
      (is (< late (* 3 early)) (str "late " late " ns vs early " early " ns")))))

;; -----------------------------------------------------------------------------
;; Review fixes: structure, single steps, the controller, chains vs exact
;; -----------------------------------------------------------------------------

(defn- cond-keyed
  "A keyed form under a branch: b moved false → true → false re-runs the
  root without reaching it."
  []
  (tracked-model []
                 (let [b (sample (dist/flip 0.5) :id :b)]
                   (if b
                     {:b true
                      :zs (tracked/keyed [i (range 3) :key identity]
                                         (let [z (sample (dist/flip 0.5) :id [:z i])]
                                           (observe (dist/normal (if z 1.0 -1.0) 1.0) 0.7 :id [:x i])
                                           z))}
                     (do (factor (* 3 (Math/log 0.3)))
                         {:b false :zs nil})))))

(defn- cond-flat []
  (task
   (let [b (sample (dist/flip 0.5) :id :b)]
     (if b
       (loop [i 0 zs []]
         (if (< i 3)
           (let [z (sample (dist/flip 0.5) :id [:z i])]
             (observe (dist/normal (if z 1.0 -1.0) 1.0) 0.7 :id [:x i])
             (recur (inc i) (conj zs z)))
           {:b true :zs zs}))
       (do (factor (* 3 (Math/log 0.3)))
           {:b false :zs nil})))))

(deftest a-keyed-form-a-re-run-does-not-reach-is-replayed
  (random/set-seed! 14)
  (with-session [s]
    (let [t0 (run s cond-keyed (itrace/policy))
          on (if (get-in t0 [:trace/entries :b :value]) t0 (move t0 :b (set-move :b true)))
          off (move on :b (set-move :b false))
          off-r (move on :b (set-move :b false) {::itrace/replay? true})]
      (is (not (cheap? off)) "the root no longer reached its keyed form: replayed")
      (is (same-entries? off off-r))
      (is (not (contains? (:trace/entries off) [:z 0])))
      (is (close? (itrace/log-weight off) (itrace/log-weight off-r)))
      (testing "back on, then a move of an item: no stale computation is re-run"
        (let [on' (move off :b (set-move :b true))
              a [:z 1]
              v (not (get-in on' [:trace/entries a :value]))
              z (move on' a (set-move a v))
              z-r (move on' a (set-move a v) {::itrace/replay? true})]
          (is (cheap? z))
          (is (= v (get-in z [:trace/entries a :value])))
          (is (contains? (::itrace/changed z) a))
          (is (same-entries? z z-r))
          (is (= (:trace/result z) (:trace/result z-r)))
          (is (close? (itrace/mh-log-ratio on' z (constantly 0.0) nil nil (::itrace/changed z))
                      (itrace/mh-log-ratio on' z-r (constantly 0.0) (::itrace/restart z-r)))))))))

(defn- support-shift
  "v's support depends on z: flipping z leaves the kept v outside it."
  []
  (tracked-model []
                 (tracked/keyed [i (range 3) :key identity]
                                (let [z (sample (dist/flip 0.5) :id [:z i])
                                      v (sample (if z (dist/uniform 0.0 1.0) (dist/uniform 2.0 3.0)) :id [:v i])]
                                  (observe (dist/normal v 1.0) 1.5 :id [:y i])
                                  z))))

(defn- both-ways [t a policy]
  [(move t a policy) (move t a policy {::itrace/replay? true})])

(defn- same-step? [t [cheap replayed]]
  (let [score (itrace/tempered-score 1.0)]
    (and (cheap? cheap)
         (not (cheap? replayed))
         (same-entries? cheap replayed)
         (= (:trace/result cheap) (:trace/result replayed))
         (close? (itrace/log-weight cheap) (itrace/log-weight replayed))
         (close? (itrace/mh-log-ratio t cheap (constantly 0.0) nil score (::itrace/changed cheap))
                 (itrace/mh-log-ratio t replayed (constantly 0.0) (::itrace/restart replayed) score)))))

(deftest single-steps-match-the-replayed-steps
  (testing "a draw from the prior (:log-proposal)"
    (random/set-seed! 15)
    (with-session [s]
      (let [t (run s mixture (itrace/policy))
            a [:z 3]
            prior (itrace/policy {:keep? true :draw (itrace/targeted #{a} itrace/prior-draw)})
            [c :as pair] (both-ways t a prior)]
        (is (number? (get-in c [:trace/entries a :note :log-proposal])))
        (is (same-step? t pair)))))
  (testing "a kept value outside its new support is redrawn"
    (random/set-seed! 16)
    (with-session [s]
      (let [t (run s support-shift (itrace/policy))
            a [:z 1]
            [c :as pair] (both-ways t a (flip-move a))]
        (is (:redrawn? (get-in c [:trace/entries [:v 1] :note])))
        (is (same-step? t pair)))))
  (testing "constraints on tracked sites"
    (random/set-seed! 17)
    (with-session [s]
      (let [t (run s mixture (itrace/policy {:constraints {[:z 0] true}}))
            on-target (itrace/policy {:keep? true :constraints {[:z 0] true [:z 2] false}})
            [c :as pair] (both-ways t [:z 2] on-target)]
        (is (:constrained? (get-in c [:trace/entries [:z 2] :note])))
        (is (:constrained? (get-in c [:trace/entries [:z 0] :note])))
        (is (same-step? t pair))
        (testing "a constraint that changes a site the move does not target replays"
          (is (not (cheap? (move t [:z 2] (itrace/policy {:keep? true :constraints {[:z 0] false
                                                                                    [:z 2] false}}))))))))))

(deftest moves-a-replay-would-make-differently-replay
  (random/set-seed! 18)
  (with-session [s]
    (let [t (run s mixture (itrace/policy))
          a [:z 0]]
      (testing "without :keep?"
        (is (not (cheap? (move t a (itrace/policy {:draw (fn [sp _] (when (= a (:savepoint/address sp))
                                                                      {:value true :symmetric? true}))}))))))
      (testing "an option outside the allow-list"
        (is (not (cheap? (move t a (itrace/policy {:keep? true :simulate-observed? true}))))))
      (testing "a :draw not made by itrace/targeted"
        (is (not (cheap? (move t a (itrace/policy {:keep? true
                                                   :draw (fn [sp old] (when (#{[:z 0] [:z 1]} (:savepoint/address sp))
                                                                        {:value (not (:value old)) :symmetric? true}))}))))))
      (testing "a wrapper can require the whole replay even if it copies policy metadata"
        (let [policy (itrace/policy {:keep? true})
              wrapper (with-meta (fn [sp old] (policy sp old)) (meta policy))]
          (is (not (cheap? (move t a wrapper))))))
      (testing "copying a targeted draw's metadata cannot hide extra decisions"
        (let [draw (itrace/targeted #{a} itrace/prior-draw)
              other [:z 1]
              old (get-in t [:trace/entries other :value])
              wrapper (with-meta (fn [sp entry]
                                   (if (= other (:savepoint/address sp))
                                     {:value (not (:value entry)) :symmetric? true}
                                     (draw sp entry)))
                        (meta draw))
              policy (itrace/policy {:keep? true :draw wrapper})
              result (move t a policy)]
          (is (not (cheap? result)))
          (is (= (not old) (get-in result [:trace/entries other :value])))))
      (testing "a targeted :draw is cheap"
        (is (cheap? (move t a (itrace/policy {:keep? true
                                              :draw (itrace/targeted #{a} (fn [_ old] {:value (not (:value old))
                                                                                       :symmetric? true}))}))))))))

(deftest the-controller-is-the-policy-the-driver-runs-with
  (let [seen (atom #{})
        inner (itrace/policy)
        wrapper (with-meta (fn [sp old]
                             (when (= itrace/choose-site (:savepoint/site sp))
                               (swap! seen conj (:savepoint/address sp)))
                             (inner sp old))
                  (meta inner))]
    (random/set-seed! 19)
    (with-session [s] (run s mixture wrapper))
    (is (every? @seen (map #(vector :z %) (range (count points)))) "a run")
    (reset! seen #{})
    (b/run-infer 41 #(infer/infer mixture {:method :smc :particles 4 :policy wrapper}))
    (is (contains? @seen [:z 0]) "SMC")
    (testing "a wrapper's check applies to tracked sites"
      (let [strict (with-meta (fn [sp old]
                                (when (= [:z 2] (:savepoint/address sp))
                                  (throw (ex-info "refused by the wrapper" {:type ::wrapper-refused})))
                                (inner sp old))
                     (meta inner))]
        (with-session [s]
          (is (caused-by? ::wrapper-refused (:trace/error (run s mixture strict)))))))))

;; --- MH chains against exact enumeration -------------------------------------

(def ^:private ys [0.8 -0.3 1.1])

(defn- count-keyed []
  (tracked-model []
                 (let [k (sample (dist/uniform-discrete 1 4) :id :k)
                       zs (tracked/keyed [i (range k) :key identity]
                                         (let [z (sample (dist/flip 0.4) :id [:z i])]
                                           (observe (dist/normal (if z 1.0 -1.0) 1.0) (nth ys i) :id [:x i])
                                           z))]
                   {:k k :zs zs})))

(defn- count-flat []
  (task
   (let [k (sample (dist/uniform-discrete 1 4) :id :k)]
     (loop [i 0 zs []]
       (if (< i k)
         (let [z (sample (dist/flip 0.4) :id [:z i])]
           (observe (dist/normal (if z 1.0 -1.0) 1.0) (nth ys i) :id [:x i])
           (recur (inc i) (conj zs z)))
         {:k k :zs zs})))))

(defn- branch-keyed []
  (tracked-model []
                 (tracked/keyed [i (range 3) :key identity]
                                (let [z (sample (dist/flip 0.5) :id [:z i])
                                      v (if z (sample (dist/flip 0.3) :id [:a i]) (sample (dist/flip 0.7) :id [:c i]))]
                                  (observe (dist/normal (cond (and z v) 2.0 z 1.0 v -1.0 :else 0.0) 1.0) (nth ys i) :id [:y i])
                                  [z v]))))

(defn- branch-flat []
  (task
   (loop [i 0 out []]
     (if (< i 3)
       (let [z (sample (dist/flip 0.5) :id [:z i])
             v (if z (sample (dist/flip 0.3) :id [:a i]) (sample (dist/flip 0.7) :id [:c i]))]
         (observe (dist/normal (cond (and z v) 2.0 z 1.0 v -1.0 :else 0.0) 1.0) (nth ys i) :id [:y i])
         (recur (inc i) (conj out [z v])))
       out))))

(defn- indicator [f] (fn [r] (if (f r) 1.0 0.0)))

(def ^:private marginals
  {:cond (into [[:b (indicator :b)]]
               (for [i (range 3)] [[:z i] (indicator #(and (:b %) (nth (:zs %) i)))]))
   :count (into (vec (for [k (range 1 4)] [[:k k] (indicator #(= k (:k %)))]))
                (for [i (range 3)] [[:z i] (indicator #(and (< i (:k %)) (nth (:zs %) i)))]))
   :branch (vec (for [i (range 3) [label f] [[:z (fn [[z _]] z)]
                                             [:a (fn [[z v]] (and z v))]
                                             [:c (fn [[z v]] (and (not z) v))]]]
                  [[label i] (indicator #(f (nth % i)))]))})

(def ^:private chain-cases
  [[:cond cond-keyed cond-flat]
   [:count count-keyed count-flat]
   [:branch branch-keyed branch-flat]])

(defn- chain
  "`iterations` MH moves (`itrace/mh-chain`, uniform site selection, prior
  proposals) on `model` from a seeded run: the results after `burn` moves,
  and how many accepted moves were cheap (`keyed-update`)."
  [case model seed iterations burn]
  (println "tracked chain" case "seed" seed "starting" iterations "moves")
  (flush)
  (random/set-seed! seed)
  (with-session [s]
    (let [t (run s model (itrace/policy))
          results (volatile! (transient []))
          cheap (volatile! 0)
          step (volatile! 0)
          p (promise)]
      ((async/op-of (itrace/mh-chain t iterations
                                     {:first-iteration 0
                                      :on-step (fn [{t :trace accepted? :accepted?}]
                                                 (when (and accepted? (cheap? t)) (vswap! cheap inc))
                                                 (let [completed (vswap! step inc)]
                                                   (when (zero? (mod completed 10000))
                                                     (println "tracked chain" case "seed" seed "completed" completed "of" iterations)
                                                     (flush))
                                                   (when (>= completed burn)
                                                     (vswap! results conj! (:trace/result t)))))}))
       #(deliver p [:ok %]) #(deliver p [:error %]))
      (let [[k v] (deref p 1200000 [:error (ex-info "chain timed out" {})])]
        (when (= :error k) (throw v)))
      {:results (persistent! @results) :cheap @cheap})))

(defn- mean-of [f results] (/ (transduce (map f) + 0.0 results) (count results)))

(defn chain-vs-exact
  "{case {:marginals {marginal [chain exact]} :cheap [n n]}}: two MH chains
  on each tracked model against exact enumeration of its savepoint model,
  with the number of accepted cheap moves of each chain."
  [iterations]
  (into {}
        (for [[case keyed-model flat-model] chain-cases]
          (let [exact (b/run-infer 50 #(infer/infer flat-model {:method :enumerate}))
                chains [(chain case keyed-model 51 iterations 1000)
                        (chain case keyed-model 52 iterations 1000)]
                results (into [] (mapcat :results) chains)]
            [case {:cheap (mapv :cheap chains)
                   :marginals (into {} (for [[label f] (marginals case)]
                                         [label [(mean-of f results) (:mean (d/summary exact f))]]))}]))))

(deftest ^:slow mh-chains-recover-every-latent-marginal
  ;; The default run (including CI) executes all six long chains;
  ;; `-e :slow` leaves this test out locally.
  (doseq [[case {:keys [cheap marginals]}] (chain-vs-exact 120000)]
    (println "tracked chains" case "accepted cheap moves per chain" cheap)
    (testing (name case)
      ;; the chains must have moved by re-running items, not only by replays
      ;; (a policy-admits? regression would still match the exact values)
      (is (every? #(< 10000 %) cheap) (str case " accepted cheap moves per chain: " cheap))
      (doseq [[label [chain exact]] marginals]
        (is (< (Math/abs (- chain exact)) 0.012) (str case " " label ": chain " chain " exact " exact))))))
