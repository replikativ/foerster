(ns org.replikativ.foerster.tracked-portable-test
  "Tracked regions in both runtimes: importance sampling over a tracked
  model, and Metropolis-Hastings moves on its keyed sites (cheap moves)."
  (:require #?(:clj [clojure.test :refer [deftest is]]
               :cljs [cljs.test :refer-macros [deftest is async]])
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.program :as ip]
            [org.replikativ.foerster.moves.kernel :as k]
            [org.replikativ.foerster.effects :refer [sample observe]]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.foerster.runtime.async :as async :refer [await-op]]
            [org.replikativ.foerster.tracked :as tracked]
            [org.replikativ.spindel.core :as spindel :refer [task]])
  #?(:cljs (:require-macros [org.replikativ.spindel.core :as spindel :refer [task]]
                            [org.replikativ.foerster.runtime.async :refer [await-op]]
                            [org.replikativ.foerster.tracked :as tracked])))

(defn- run-spin
  "Run `task-fn`'s task in a fresh world; `check` gets its result."
  [task-fn check done]
  (let [context (spindel/world)
        finish (fn [outcome] (check outcome) (done))]
    (binding [spindel/*world* context]
      ((async/op-of (task-fn)) finish finish))))

(defn- model []
  ;; μᵢ ~ N(0, 1), yᵢ ~ N(μᵢ, 1), yᵢ = 1: each posterior mean 0.5
  (tracked/tracked-model []
                         (let [mus (tracked/keyed [i (range 2) :key identity]
                                                  (let [mu (sample (dist/normal 0.0 1.0) :id [:mu i])]
                                                    (observe (dist/normal mu 1.0) 1.0 :id [:y i])
                                                    mu))]
                           (first mus))))

(defn- check-posterior [measure]
  (is (= 400 (count (m/get-particles measure))))
  (is (< (Math/abs (- 0.5 (:mean (infer/query measure identity)))) 0.2)))

(deftest importance-sampling-over-a-tracked-model
  #?(:clj (let [p (promise)]
            (run-spin #(infer/importance-sampling (fn [] (model)) 400) #(deliver p %) (fn []))
            (check-posterior (deref p 30000 ::timeout)))
     :cljs (async done
                  (run-spin #(infer/importance-sampling (fn [] (model)) 400) check-posterior done))))

(defn- moved []
  (ip/run {:seed 17}
          (fn [scope]
            (task
             (let [p (await-op (ip/initialize scope (ip/trace-target (fn [] (model))) 32))
                   p (await-op (ip/move scope p (k/single-site-mh-kernel 3)))]
               (ip/finish scope p))))))

(deftest mh-moves-on-a-tracked-model
  (let [check (fn [result]
                (is (= 32 (count (m/get-particles result))))
                (is (every? number? (map (comp m/get-value first) (m/get-particles result)))))]
    #?(:clj (let [p (promise)]
              (run-spin moved #(deliver p %) (fn []))
              (check (deref p 30000 ::timeout)))
       :cljs (async done (run-spin moved check done)))))
