(ns org.replikativ.foerster.capability-test
  (:require [clojure.test :refer [deftest is]]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.benchmark-test :as b]
            [org.replikativ.foerster.block :as block]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.diagnostics :as diag]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [sample observe factor]]
            [org.replikativ.foerster.inference.planning :as planning]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.spindel.core :refer [task]]))

(def residual
  (a/model [forecast ys]
           (let [bias (sample (d/normal (first forecast) 1.0) :id :bias)
                 offset (sample (d/normal bias 1.0) :id :offset)]
             (factor (* -0.1 bias bias))
             (loop [i 0]
               (when (< i (count ys))
                 (observe (d/normal (+ offset (nth forecast i)) 1.0) (nth ys i) :id [:y i])
                 (recur (inc i))))
             offset)))

(def changing
  (a/model [flag]
           (if flag (sample (d/normal 0.0 1.0) :id :x) 0.0)))

(deftest changing-inputs-fixed-structure
  (let [ys [1.0 -1.0]
        blk (planning/conditional-block :residual residual ys)
        x (double-array [0.5 0.2])]
    (is (= 2 (block/dimension blk)))
    (is (nil? (block/capability blk :value+grad)))
    (is (thrown? clojure.lang.ExceptionInfo (block/value+grad (block/block-dist blk [1.0 2.0]) x)))
    (doseq [forecast [[0.3 1.0] [0.7 -0.5] [0.3 1.0]]]
      (let [prior (+ (d/logpdf (d/normal (first forecast) 1.0) 0.5)
                     (d/logpdf (d/normal 0.5 1.0) 0.2))
            rows (into {} (map-indexed (fn [i y] [[:y i] (d/logpdf (d/normal (+ 0.2 (nth forecast i)) 1.0) y)]) ys))]
        (is (= prior ((block/capability blk :sample-log-density) x forecast)))
        (is (= rows ((block/capability blk :pointwise) x forecast)))
        (is (< (Math/abs (- (d/logpdf (block/block-dist blk forecast) (vec x))
                            (+ prior -0.025 (reduce + (vals rows))))) 1e-12))))
    (is (thrown? clojure.lang.ExceptionInfo (planning/conditional-block :changing changing)))
    (is (thrown? clojure.lang.ExceptionInfo (planning/conditional-block :wrong residual)))))

(deftest trace-simulator-with-a-compiled-conditional
  (let [blk (planning/conditional-block :residual residual [1.0 -1.0])
        calls (atom 0)
        model (fn [] (task
                      (let [branch (sample (d/flip 0.4) :id :branch)
                            forecast (do (swap! calls inc) (if branch [0.3 1.0] [0.7 -0.5]))
                            [bias offset] (sample (block/block-dist blk forecast) :id :residual)]
                        [branch bias offset])))
        p (b/run-infer 9 #(infer/infer model {:method :rmh :iterations 80 :burn 10 :chains 1 :seed [12 23]}))
        results (mapv m/get-value (m/get-contexts p))]
    (is (= 70 (count results)))
    (is (= #{true false} (set (map first results))))
    (is (> (count (distinct (map second results))) 2))
    (is (<= 1 @calls 81))
    (is (= #{[:residual [:y 0]] [:residual [:y 1]]}
           (set (keys (first (diag/pointwise-log-likelihood p))))))))

(deftest constrained-density-does-not-invent-a-gradient
  (let [b (block/block {:block/id :scale :block/coordinates :constrained
                        :block/latents [{:name :sigma :shape [] :support :positive}]}
                       {:log-density (fn [x _] (- (aget ^doubles x 0)))})
        law (block/block-dist b nil)]
    (is (nil? (block/capability b :value+grad)))
    (is (= -1.0 (d/logpdf law [0.0])))
    (is (= ::block/missing-capabilities
           (try (block/value+grad! law (double-array [0.0]))
                (catch clojure.lang.ExceptionInfo e (:type (ex-data e))))))))

(deftest emitted-chunks-carry-runtime-inputs
  (let [ys (vec (repeat 130 1.0))
        b (planning/conditional-block :long residual ys)
        score (block/capability b :pointwise)
        x (double-array [0.0 0.0])]
    (doseq [level [0.0 1.0]]
      (let [rows (score x (vec (repeat 130 level)))]
        (is (= 130 (count rows)))
        (is (= (d/logpdf (d/normal level 1.0) 1.0) (rows [:y 129])))))))
