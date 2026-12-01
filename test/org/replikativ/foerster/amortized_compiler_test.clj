(ns org.replikativ.foerster.amortized-compiler-test
  (:refer-clojure :exclude [await])
  (:require [clojure.test :refer [deftest is]]
            [org.replikativ.foerster.amortized.compiler :as c]
            [org.replikativ.foerster.amortized :as a]
            [org.replikativ.foerster.core :as inference]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [sample observe]]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.foerster.runtime.async :as async :refer [await-op]]
            [org.replikativ.spindel.core :as spindel :refer [task]]))

(defn ordinary-simulator []
  (task (let [z (sample (d/normal 0 1)) x (sample (d/normal z 1))]
          {:latent z :reading x})))

(defn- run [factory]
  (let [p (promise)]
    (binding [spindel/*world* (spindel/world)]
      ((async/op-of (factory)) #(deliver p [:ok %]) #(deliver p [:error %])))
    (let [[k v] (deref p 30000 [:error (ex-info "timed out" {})])]
      (if (= :ok k) v (throw v)))))

(deftest existing-defn-needs-no-manual-schema-or-mask
  (let [atask (c/compile #'ordinary-simulator)
        rows (run #(a/examples atask 3))]
    (is (= #{:latent :reading} (set (map :name (:schema atask)))))
    (is (= [[:latent :reading]] (:attention-edges atask)))
    (is (= :any (:conditionings atask)))
    (is (= 3 (count rows)))
    (is (every? #(= #{:latent :reading} (set (keys %))) rows))
    (is (= [true false] (:observed (a/condition atask {:latent 1.0}))))))

(deftest co-parents-are-connected-for-posterior-inference
  (let [model (c/model [] (let [a (sample (d/normal 0 1) :id :a)
                                b (sample (d/normal 0 1) :id :b)
                                y (sample (d/normal (+ a b) 1) :id :y)] [a b y]))
        atask (c/compile model)]
    (is (= #{#{:a :b} #{:a :y} #{:b :y}} (set (map set (:attention-edges atask)))))
    (is (= :factor-scope-cliques (get-in atask [:semantics :attention])))))

(deftest public-core-effects-are-recognized
  (let [model (c/model [] (let [x (inference/sample (d/normal 0 1) :id :x)
                                y (inference/sample (d/normal x 1) :id :y)] {:x x :y y}))
        atask (c/compile model)]
    (is (= [[:x :y]] (:attention-edges atask)))
    (is (= 2 (count (run #(a/examples atask 2)))))))

(deftest plate-instances-infer-hierarchical-identities
  (let [model (c/model [n] (loop [i 0 xs []]
                             (if (= i n) xs
                                 (recur (inc i) (conj xs (sample (d/normal 0 1) :id [:x i]))))))
        atask (c/compile model {:args [3]})]
    (is (= [[:x 0] [:x 1] [:x 2]] (mapv :name (:schema atask))))
    (is (= #{[:x 0] [:x 1] [:x 2]} (set (keys (first (run #(a/examples atask 1)))))))))

(deftest types-are-derived-from-declared-distributions
  (let [model (c/model [] (let [i (sample (d/flip 0.3) :id :i)
                                x (sample (d/exponential 2.0) :id :x)
                                p (sample (d/beta 2.0 3.0) :id :p)] [i x p]))
        atask (c/compile model)]
    (is (= [:finite :positive :interval] (mapv :type (:schema atask))))
    (is (= [false true] (get-in atask [:schema 0 :values])))))

(deftest variable-trace-structure-is-not-guessed-from-one-run
  (let [model (c/model [] (if (sample (d/flip 0.5) :id :branch)
                            (sample (d/normal 0 1) :id :x) 0.0))]
    (is (thrown? Exception (c/compile model)))))

(deftest opaque-effects-get-conservative-connectivity
  (let [opaque (fn [x] (* x x))
        model (c/model [] (let [x (sample (d/normal 0 1) :id :x)
                                y (sample (d/normal 0 1) :id :y)
                                z (sample (d/normal (opaque x) 1) :id :z)] [x y z]))
        atask (c/compile model)]
    (is (= 3 (count (:attention-edges atask))))
    (is (= :dense-conservative (get-in atask [:semantics :attention])))))

(deftest causal-noise-reconstruction-is-derived-after-an-explicit-declaration
  (let [model (c/model [] (let [z (sample (d/normal 0 1) :id :z)
                                x (observe (d/normal z 1) 100.0 :id :x)] {:z z :x x}))
        atask (c/compile model {:causal? true})
        backend {:id :oracle :sample (fn [_ request {:keys [draws]}]
                                       (task (vec (repeat draws [2.0 (second (:values request))]))))}
        worlds (run #(task (let [artifact (a/artifact atask backend {})
                                 posterior (await-op (a/infer artifact {:x 4.0} {:draws 3 :targets [:z]}))]
                             (await-op (a/worlds artifact posterior {:x 4.0} [[:changed {:z {:do 0.0}}]])))))]
    (is (= 3 (count worlds)))
    (is (every? #(= {:z 0.0 :x 2.0} (get-in % [:worlds :changed])) worlds))))

(deftest marginal-query-retains-other-latents-for-causal-reconstruction
  (let [model (c/model [] (let [z (sample (d/normal 0 1) :id :z)
                                x (sample (d/normal z 1) :id :x)
                                y (sample (d/normal (+ (* 2 x) z) 1) :id :y)] {:z z :x x :y y}))
        atask (c/compile model {:causal? true})
        backend {:id :oracle :sample (fn [_ _ {:keys [draws]}] (task (vec (repeat draws [2.0 4.0 7.0]))))}
        [posterior worlds] (run #(task (let [artifact (a/artifact atask backend {})
                                             posterior (await-op (a/infer artifact {:y 7.0} {:draws 2 :targets [:z]}))
                                             worlds (await-op (a/worlds artifact posterior {:y 7.0} [[:changed {:z {:do 0.0}}]]))]
                                         [posterior worlds])))]
    (is (= {:z 2.0} (m/get-value (ffirst (m/get-particles posterior)))))
    (is (every? #(= {:z 0.0 :x 2.0 :y 1.0} (get-in % [:worlds :changed])) worlds))))

(deftest trace-less-predictive-replay-does-not-silently-draw-the-prior
  (let [posterior (m/empirical [[(m/sample-particle {:z 100.0} nil) 0.0]])]
    (is (thrown? Exception
                 (run #(inference/predictive (fn [] (ordinary-simulator)) posterior 1))))))
