(ns org.replikativ.foerster.ordered.warmup
  "Host-side pilot runs. Selection returns an ordinary, fixed kernel.
  No pilot state, adaptation or discarded samples enter retained sampling.")

(defn- variance [xs]
  (let [m (/ (reduce + 0.0 xs) (count xs))]
    (/ (reduce (fn [v x] (let [d (- x m)] (+ v (* d d)))) 0.0 xs)
       (dec (count xs)))))

(defn- efficiency [chains batch]
  ;; Batch means estimate the variance inflation. Pool batches across
  ;; independent starts, without ever spanning a chain boundary.
  (let [v (variance (mapcat identity chains))
        batches (for [chain chains xs (partition batch chain)]
                  (/ (reduce + 0.0 xs) batch))
        vb (variance batches)]
    (if (and (pos? v) (pos? vb) (Double/isFinite v) (Double/isFinite vb)
             (every? #(pos? (variance %)) chains))
      (min 1.0 (/ v (* batch vb)))
      0.0)))

(defn summarize
  "Rank by the weakest estimated ESS/s over coordinates and centered
  squares. The estimate is for selection only. Validate independently."
  [runs batch]
  (let [chains (mapv :draws runs)
        n (count (first chains))
        d (count (ffirst chains))
        times (mapv :seconds runs)]
    (when-not (and (<= 2 (count chains)) (pos-int? batch) (> batch 1)
                   (>= n (* 4 batch)) (zero? (mod n batch)) (pos? d)
                   (every? #(and (number? %) (pos? %) (Double/isFinite (double %))) times)
                   (every? #(= n (count %)) chains)
                   (every? (fn [row]
                             (and (= d (count row))
                                  (every? #(and (number? %) (Double/isFinite (double %))) row)))
                           (mapcat identity chains)))
      (throw (ex-info "Invalid pilot observations" {:reason :invalid-pilot})))
    (let [total (* n (count chains))
          seconds (reduce + times)
          metrics (mapv (fn [j]
                          (let [xs (mapv #(mapv (fn [row] (nth row j)) %) chains)
                                center (/ (reduce + 0.0 (mapcat identity xs)) total)
                                square (fn [x] (let [r (- x center)] (* r r)))]
                            [(efficiency xs batch)
                             (efficiency (mapv #(mapv square %) xs) batch)]))
                        (range d))]
      {:seconds seconds :draws total :efficiencies metrics
       :score (* (/ total seconds) (reduce min (mapcat identity metrics)))})))

(defn select-kernel
  "Run each candidate once per pilot seed in rotating order. run! takes
  a kernel and seed and returns {:seconds s :draws [[x ...] ...]}.
  All candidates must target the same model and cover the same latents.
  Supply fresh seeds and a fresh chain for retained inference."
  [candidates seeds batch run!]
  (let [ids (mapv first candidates)
        n (count ids)]
    (when-not (and (vector? candidates) (pos? n) (= n (count (set ids)))
                   (every? keyword? ids) (<= 2 (count seeds))
                   (= (count seeds) (count (set seeds))))
      (throw (ex-info "Invalid pilot design" {:reason :invalid-design})))
    (let [runs (reduce (fn [acc [i seed]]
                         (reduce (fn [acc j]
                                   (let [[id kernel] (candidates (mod (+ i j) n))]
                                     (update acc id (fnil conj []) (run! kernel seed))))
                                 acc (range n)))
                       {} (map-indexed vector seeds))
          reports (mapv #(assoc (summarize (runs %) batch) :id %) ids)
          best (reduce #(if (> (:score %2) (:score %1)) %2 %1) reports)]
      (when-not (apply = (map (juxt :draws #(count (:efficiencies %))) reports))
        (throw (ex-info "Mismatched pilot shapes" {:reason :invalid-design})))
      (when-not (pos? (:score best))
        (throw (ex-info "No usable pilot" {:reason :stuck})))
      {:id (:id best) :kernel (get (into {} candidates) (:id best)) :reports reports})))
