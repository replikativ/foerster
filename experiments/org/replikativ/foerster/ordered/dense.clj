(ns org.replikativ.foerster.ordered.dense
  "Fixed-length, identity-mass HMC for whole numerical scores only.
  Internal positions and momenta are private to one chain."
  (:require [org.replikativ.foerster.ordered.complete :as complete]
            [org.replikativ.foerster.random :as random]
            [org.replikativ.foerster.dist :as d]))

(set! *warn-on-reflection* true)

(defn prepare [app backend options]
  (let [{:keys [addresses segments] :as plan} (complete/plan app options)
        binding (backend segments)]
    (when-not (and (= addresses (:addresses binding)) (ifn? (:value+grad binding)))
      (throw (ex-info "Backend coordinate mismatch" {:reason :layout})))
    (assoc (select-keys plan [:addresses :noncentered :decode :result]) :value+grad (:value+grad binding))))

(defn- kinetic ^double [^doubles p]
  (loop [i 0 s 0.0]
    (if (< i (alength p))
      (let [x (aget p i)] (recur (inc i) (+ s (* x x))))
      (* 0.5 s))))

(defn- evaluate [value+grad ^doubles q]
  (let [[v g :as result] (value+grad q)]
    (when-not (and (number? v) (Double/isFinite (double v))
                   (= (count g) (alength q)) (every? #(and (number? %) (Double/isFinite (double %))) g))
      (throw (ex-info "Invalid numerical evaluation" {:reason :invalid-evaluation})))
    result))

(defn- kick! [^doubles p ^double h g]
  (dotimes [i (alength p)] (aset p i (+ (aget p i) (* h (double (nth g i)))))))

(defn- integrate!
  "Mutate private trial buffers only. The backend must not retain q.
  Reuse the force at the initial point and return the final score and force."
  [value+grad ^doubles q ^doubles p g eps steps]
  (let [h (double eps)]
    (kick! p (* 0.5 h) g)
    (loop [i 1]
      (dotimes [j (alength q)] (aset q j (+ (aget q j) (* h (aget p j)))))
      (let [[_ grad :as state] (evaluate value+grad q)]
        (kick! p (if (= i steps) (* 0.5 h) h) grad)
        (if (= i steps) state (recur (inc i)))))))

(defn chain
  "Sample in internal coordinates from an explicit initial vector.
  Expose only decoded immutable retained results. No live Spindel world."
  [{:keys [addresses value+grad decode result] :or {result identity}} initial {:keys [seed burn draws eps steps]}]
  (let [dim (count addresses)]
    (when-not (and (some? seed) (pos-int? steps) (pos-int? draws) (nat-int? burn)
                   (number? eps) (pos? eps) (Double/isFinite (double eps))
                   (pos? dim) (= dim (count initial)) (every? #(Double/isFinite (double %)) initial))
      (throw (ex-info "Invalid chain configuration" {:reason :invalid-chain})))
    (random/with-stream*
      seed ::chain
      (fn []
        (let [normal (d/normal 0 1)
              start (double-array initial)
              p (double-array dim)]
          (loop [i 0 q start trial (double-array dim) [lp g :as state] (evaluate value+grad start)
                 accepted 0 out (transient [])]
            (if (= i (+ burn draws))
              {:accepted accepted :draws (persistent! out)}
              (do
                (System/arraycopy q 0 trial 0 dim)
                (dotimes [j dim] (aset p j (double (d/draw normal))))
                (let [k (kinetic p)
                      [candidate _ :as proposal] (integrate! value+grad trial p g eps steps)
                      ratio (+ (- (double candidate) (double lp)) (- k (kinetic p)))
                      accept? (< (Math/log (random/uniform01)) ratio)
                      next-q (if accept? trial q)]
                  (recur (inc i) next-q (if accept? q trial)
                         (if accept? proposal state) (if accept? (inc accepted) accepted)
                         (if (< i burn) out (conj! out (result (decode next-q))))))))))))))
