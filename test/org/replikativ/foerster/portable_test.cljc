(ns org.replikativ.foerster.portable-test
  "Inference runs in both runtimes: savepoint SMC on a conjugate model."
  (:refer-clojure :exclude [await])
  (:require #?(:clj [clojure.test :refer [deftest is]]
               :cljs [cljs.test :refer-macros [deftest is async]])
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.program :as ip]
            [org.replikativ.foerster.moves.kernel :as k]
            [org.replikativ.foerster.moves.pair :as pair]
            [org.replikativ.foerster.causal.counterfactual :as cf]
            [org.replikativ.foerster.effects :refer [sample observe]]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.foerster.weights :as weights]
            [org.replikativ.foerster.runtime.trace :as itrace]
            [org.replikativ.foerster.runtime.async :as async :refer [await-op]]
            [org.replikativ.spindel.core :as spindel :refer [task]])
  #?(:cljs (:require-macros [org.replikativ.spindel.core :as spindel :refer [task]])))

(defn- run-spin
  "Run `task` (a spin) in a fresh context; `check` gets its result."
  [task-fn check done]
  (let [context (spindel/world)
        finish (fn [outcome] (check outcome) (done))]
    (spindel/with-world context
      ((async/op-of (task-fn)) finish finish))))

(defn- conjugate-model []
  ;; μ ~ N(0, 1), y ~ N(μ, 1), y = 1: posterior mean 0.5
  (task
   (let [mu (sample (dist/normal 0.0 1.0) :id :mu)]
     (observe (dist/normal mu 1.0) 1.0 :id :y)
     mu)))

(defn- check-posterior [measure]
  (is (= 200 (count (m/get-particles measure))))
  (is (< (Math/abs (- 0.5 (:mean (infer/query measure identity)))) 0.2)))

(deftest a-law-with-no-density-is-known-in-both-runtimes
  (let [law (dist/generative [:answer] (constantly :x))]
    (is (dist/law-identity? law))
    (is (not (dist/law-identity? (dist/normal 0.0 1.0))))
    (is (= [:answer] (dist/law-id law)))
    (is (dist/same-law? law (dist/generative [:answer] (constantly :y))))
    (is (not (dist/same-law? law (dist/generative [:other] (constantly :x)))))
    (is (not (dist/same-law? law (dist/normal 0.0 1.0))))
    (is (not (dist/same-law? (dist/normal 0.0 1.0) law)))
    (is (dist/same-law? (dist/normal 0.0 1.0) (dist/normal 1.0 2.0)))))

(deftest smc-on-a-conjugate-model
  #?(:clj (let [p (promise)]
            (run-spin #(infer/smc-infer (fn [] (conjugate-model)) 200) #(deliver p %) (fn []))
            (check-posterior (deref p 30000 ::timeout)))
     :cljs (async done
                  (run-spin #(infer/smc-infer (fn [] (conjugate-model)) 200) check-posterior done))))

(deftest measures-are-portable
  (let [measure (m/empirical [[(m/sample-particle :a {}) (Math/log 1.0)]
                              [(m/sample-particle :b {}) (Math/log 3.0)]])]
    (is (= [0.25 0.75] (mapv #(/ (Math/round (* 100 %)) 100.0)
                             (weights/normalize-log-weights (mapv second (m/get-particles measure))))))
    (is (< (Math/abs (- (m/effective-sample-size measure) 1.6)) 1e-9))))

(defn- causal-model []
  (task
   (let [x (sample (dist/normal 0 1) :id :x)
         y (sample (dist/normal (* 2 x) 1) :id :y)]
     {:x x :y y})))

(defn- check-twins [population]
  (is (= 1 (count population)))
  (is (= :complete (:status (first population))))
  (is (= {:x 2.0 :y 5.0} (get-in population [0 :worlds :shifted])))
  (is (= {:x 3.0 :y 7.0} (get-in population [0 :worlds :nested]))))

(deftest counterfactual-world-composition-is-portable
  (let [task #(cf/query (fn [] (causal-model))
                        {:evidence {:x 1.0 :y 3.0}
                         :worlds [[:shifted {:x {:shift 1.0}}]
                                  [:nested (fn [worlds] {:x {:do (inc (get-in worlds [:shifted :x]))}})]]})]
    #?(:clj (let [p (promise)]
              (run-spin task #(deliver p %) (fn []))
              (check-twins (deref p 30000 ::timeout)))
       :cljs (async done (run-spin task check-twins done)))))

(defn- custom-inference []
  (ip/run {:seed 731}
          (fn [scope]
            (task
             (let [p (await-op (ip/initialize scope (ip/trace-target (fn [] (conjugate-model))) 64))
                   p (ip/advance scope p (ip/temperature (:target p) 1.0))
                   p (await-op (ip/resample scope p))
                   p (await-op (ip/move scope p (k/single-site-mh-kernel 2)))]
               (ip/finish scope p))))))

(deftest programmable-populations-are-portable
  (let [check (fn [result]
                (is (= 64 (count (m/get-particles result))))
                (is (= [:advance :resample :move] (mapv :operation (:history result))))
                (is (< (Math/abs (- (:log-mass result) (m/log-marginal result))) 1e-10)))]
    #?(:clj (let [p (promise)]
              (run-spin custom-inference #(deliver p %) (fn []))
              (check (deref p 30000 ::timeout)))
       :cljs (async done (run-spin custom-inference check done)))))

(deftest legacy-trace-views-equal-the-converted-trace
  ;; a stream's step measure carries views; they must behave as the eager map
  (let [d (dist/normal 0.0 1.0)
        t {:trace/entries {[:x 0] {:site :inference/choose :value 0.3
                                   :note {:dist d :log-prob -1.0}}
                           [:y 0] {:site :inference/choose :value 1.0
                                   :note {:dist d :log-prob -1.4 :observed? true}}
                           :w {:site :inference/factor :value nil :note {:log-prob -2.0}}
                           :z {:site :inference/deterministic :value 7}}
           :trace/order [[:x 0] [:y 0] :w :z]}
        eager (itrace/legacy-trace t)
        view (itrace/legacy-trace-view t)]
    (is (= 3 (count eager)))
    (is (= {:value 0.3 :distribution d :log-prob -1.0 :observed? false} (get view [:x 0])))
    (is (= {:value 7 :deterministic? true} (view :z)))
    (is (nil? (get view :w)) "a factor has no legacy entry")
    (is (= ::none (get view :w ::none)))
    (is (and (contains? view [:y 0]) (not (contains? view :w))))
    (is (= [[:y 0] (get eager [:y 0])] (vec (find view [:y 0]))))
    (is (map? view))
    (is (= eager view))
    (is (= view eager))
    (is (= (hash eager) (hash view)))
    (is (= 3 (count view)))
    (is (= (set (keys eager)) (set (keys view))))
    (is (= eager (into {} view)))
    (is (= eager (reduce-kv assoc {} view)))
    (is (= (assoc eager :a 1) (assoc view :a 1)))
    (is (= (dissoc eager :z) (dissoc view :z)))
    (is (= {:k 1} (meta (with-meta view {:k 1}))))
    (is (= (pr-str eager) (pr-str view)))))

(deftest a-hard-observation-can-repair-a-provisional-particle
  (let [model (fn [] (task (let [x (sample (dist/bernoulli 0.5) :id :x)]
                             (observe (dist/bernoulli x) 1 :id :y)
                             x)))
        move (pair/program (fn [draw {x :x} _]
                             {:updates {:x (draw :new (dist/bernoulli 1.0))}
                              :reverse {:old x} :log-jacobian 0.0})
                           (fn [draw {v :x}]
                             {:updates {:x (draw :old (dist/bernoulli 0.5))} :reverse {:new v}})
                           {:check? true})
        run #(infer/smc-infer model 32 {:anchors :all :smcp3 move :seed 333 :resample-threshold 0.0})
        check (fn [measure]
                (is (= 32 (count (m/get-particles measure))))
                (is (every? (fn [[s w]] (and (= 1 (m/get-value s))
                                             (< (Math/abs (- w (Math/log 0.5))) 1e-10)))
                            (m/get-particles measure))))]
    #?(:clj (let [p (promise)]
              (run-spin run #(deliver p %) (fn []))
              (check (deref p 30000 ::timeout)))
       :cljs (async done (run-spin run check done)))))
