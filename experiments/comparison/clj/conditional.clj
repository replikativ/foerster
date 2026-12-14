(ns comparison.conditional
  "Paired trace inference under a handwritten or compiled conditional."
  (:require [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.benchmark-test :as harness]
            [org.replikativ.foerster.block :as block]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [sample observe]]
            [org.replikativ.foerster.inference.planning :as planning]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.spindel.core :refer [task]]))

(def residual
  (a/model [forecast ys]
           (let [bias (sample (d/normal 0.0 1.0) :id :bias)]
             (loop [i 0]
               (when (< i (count ys))
                 (observe (d/normal (+ (nth forecast i) bias) 1.0) (nth ys i) :id [:y i])
                 (recur (inc i))))
             bias)))

(defn- reference [ys]
  (let [prior (d/normal 0.0 1.0)
        lp (fn [^doubles x _] (d/logpdf prior (aget x 0)))]
    (block/block {:block/id :residual :block/target :complete-conditional
                  :block/latents [{:name :bias :shape [] :support :real}]}
                 {:sample (fn [_] [(d/draw prior)])
                  :sample-log-density lp
                  :log-density (fn [^doubles x forecast]
                                 (reduce-kv (fn [v i y]
                                              (+ v (d/logpdf (d/normal (+ (nth forecast i) (aget x 0)) 1.0) y)))
                                            (lp x forecast) ys))})))

(defn- simulate [branch n]
  (let [rate (if branch 0.8 0.2)]
    (vec (take n (iterate #(+ (* rate %) 0.1) 0.0)))))

(defn- run [blk n seed]
  (let [calls (atom 0)
        model (fn [] (task
                      (let [branch (sample (d/flip 0.5) :id :branch)
                            forecast (do (swap! calls inc) (simulate branch n))
                            [bias] (sample (block/block-dist blk forecast) :id :residual)]
                        [branch bias])))
        start (System/nanoTime)
        p (harness/run-infer seed #(infer/infer model {:method :rmh :iterations 250 :chains 1
                                                       :seed [13 seed] :step-size 0.35}))
        elapsed (/ (- (System/nanoTime) start) 1e6)]
    {:ms elapsed :simulations @calls :draws (mapv m/get-value (m/get-contexts p))}))

(defn -main []
  (let [ys (vec (take 24 (cycle [0.1 0.4 0.2])))
        start (System/nanoTime)
        compiled (planning/conditional-block :residual residual ys)
        compile-ms (/ (- (System/nanoTime) start) 1e6)
        blocks {:compiled compiled :reference (reference ys)}]
    (prn {:compile-ms compile-ms})
    (doseq [seed (range 6)]
      (let [order (if (even? seed) [:reference :compiled] [:compiled :reference])
            results (mapv #(run (blocks %) (count ys) seed) order)
            [a b] results]
        (when-not (and (= (dissoc a :ms) (dissoc b :ms))
                       (= 250 (count (:draws a))) (<= 1 (:simulations a) 251)
                       (= #{true false} (set (map first (:draws a)))))
          (throw (ex-info "Mixed walks disagree or simulator ran during a block move" {:seed seed})))
        (prn {:seed seed :simulations (:simulations a) :ms (zipmap order (map :ms results))})))))
