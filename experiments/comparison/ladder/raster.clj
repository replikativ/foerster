(ns comparison.raster-ladder
  "The ladder's fixed-scale radon model as a Raster CPU block."
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]
            [org.replikativ.foerster-raster.block :as rb]
            [org.replikativ.foerster.benchmark-test :as harness]
            [org.replikativ.foerster.block :as block]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.diagnostics :as diag]
            [org.replikativ.foerster.effects :refer [sample]]
            [org.replikativ.spindel.core :refer [task]]
            [raster.core :refer [deftm]]
            [raster.arrays :as ra]
            [raster.numeric :as n]))

(load-file "experiments/comparison/ladder/inputs.clj")

;; Drop only parameter-independent constants. Coordinate zero is the
;; floor effect, followed by one intercept per observed county.
(deftm radon-lp [b :- Double offsets :- (Array double) groups :- Long county :- (Array long)
                 floors :- (Array double) ys :- (Array double) cnt :- Long] :- Double
  (let [prior (loop [i 0 acc (n/* -0.5 (n/* b b))]
                (if (< i (int groups))
                  (let [z (n// (ra/aget offsets i) 0.4)]
                    (recur (inc i) (n/- acc (n/* 0.5 (n/* z z)))))
                  acc))]
    (loop [i 0 acc prior]
      (if (< i (int cnt))
        (let [mu (n/+ (ra/aget offsets (ra/aget county i)) (n/* b (ra/aget floors i)))
              r (n// (n/- (ra/aget ys i) mu) 0.75)]
          (recur (inc i) (n/- acc (n/* 0.5 (n/* r r)))))
        acc))))

(deftm scaled-exit-lp [b :- Double offsets :- (Array double) groups :- Long county :- (Array long)
                       floors :- (Array double) ys :- (Array double) cnt :- Long] :- Double
  (let [prior (loop [i 0 acc (n/* b b)]
                (if (< i (int groups))
                  (let [z (n// (ra/aget offsets i) 0.4)]
                    (recur (inc i) (n/+ acc (n/* z z))))
                  acc))]
    (loop [i 0 acc prior]
      (if (< i (int cnt))
        (let [mu (n/+ (ra/aget offsets (ra/aget county i)) (n/* b (ra/aget floors i)))
              r (n// (n/- (ra/aget ys i) mu) 0.75)]
          (recur (inc i) (n/+ acc (n/* r r))))
        (n/* -0.5 acc)))))

(defn- prepare [lp [groups counties floors ys]]
  (let [dim (inc groups)
        data [groups (long-array counties) (double-array floors) (double-array ys) (count ys)]
        density (rb/raster-block
                 {:block/id :radon :block/target :complete-conditional
                  :block/latents [{:name :floor :shape [] :support :real}
                                  {:name :offsets :shape [groups] :support :real}]}
                 lp {:args (fn [^doubles theta inputs]
                             (into [(aget theta 0) (java.util.Arrays/copyOfRange theta 1 (int dim))] inputs))
                     :theta [0 1]})
        ld (block/capability density :log-density)
        x (double-array (map #(* 0.1 (Math/sin %)) (range dim)))
        [v g] ((block/capability density :value+grad) x data)
        error (fn [i]
                (let [h 1.0e-5 up (aclone x) down (aclone x)]
                  (aset up i (+ (aget x i) h))
                  (aset down i (- (aget x i) h))
                  (Math/abs (- (aget ^doubles g i) (/ (- (ld up data) (ld down data)) (* 2 h))))))]
    (when-not (and (< (Math/abs (- v (ld x data))) 1e-7)
                   (< (apply max (map error (range dim))) 1e-5))
      (throw (ex-info "Raster gradient check failed" {:groups groups})))
    #(task (sample (block/block-dist density data) :id :theta :init (vec (repeat dim 0.0))))))

(defn -main [src dst level n repeats & [shape]]
  (try
    (let [fixture (first (filter #(and (= "radon" (:name %)) (= level (:level %)))
                                 (comparison.ladder-inputs/read-cases src)))
          budget (parse-long n)
          rounds (parse-long repeats)
          _ (assert (and fixture (>= budget 8) (pos? rounds)))
          start (System/nanoTime)
          shape (or shape "direct")
          lp (case shape "direct" #'radon-lp "exit" #'scaled-exit-lp)
          model (prepare lp (:args fixture))
          setup (/ (- (System/nanoTime) start) 1e9)]
      (with-open [out (io/writer dst)]
        (dotimes [rep rounds]
          (let [t (System/nanoTime)
                p (harness/run-infer (+ rep 41)
                                     #(infer/infer model {:method :nuts :iterations budget
                                                          :burn (quot budget 4) :chains 4 :seed (+ rep 41)}))
                seconds (/ (- (System/nanoTime) t) 1e9)
                chains (diag/chains p first)
                summary (diag/summary p first)
                row (merge (dissoc fixture :args) (select-keys summary [:mean :sd :draws])
                           {:system "foerster-raster" :backend (str "cpu-" shape) :method "nuts" :status "ok"
                            :rep rep :budget budget :seconds seconds :setup-seconds setup :chains chains})]
            (prn (dissoc row :chains))
            (flush)
            (.write out (str (json/write-str row) "\n"))
            (.flush out)))))
    (finally (shutdown-agents))))
