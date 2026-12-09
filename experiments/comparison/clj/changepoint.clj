(ns comparison.changepoint
  (:require [clojure.data.json :as json]
            [clojure.string :as str]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.diagnostics :as diagnostics]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.effects :refer [observe sample]]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.foerster.moves.kernel :as k]
            [org.replikativ.foerster.runtime.execution :as execution]
            [org.replikativ.foerster.weights :as weights]
            [org.replikativ.spindel.core :as sp :refer [task]]))

(def ^:private data-path "experiments/comparison/data/changepoint.json")
(def ^:private seeds [17 31 73 101])

(defn- segments [lo hi node split-prior leaf-prior]
  (task
   (if (and (> (- hi lo) 1) (sample split-prior :id [:split node]))
     (let [mid (quot (+ lo hi) 2)
           left (sp/await (segments lo mid (* 2 node) split-prior leaf-prior))
           right (sp/await (segments mid hi (inc (* 2 node)) split-prior leaf-prior))]
       (into left right))
     [[lo hi (sample leaf-prior :id [:mean node])]])))

(defn- model [ys p leaf-sd obs-sd]
  (let [split-prior (dist/flip p)
        leaf-prior (dist/normal 0.0 leaf-sd)]
    (task
     (let [leaves (sp/await (segments 0 (count ys) 1 split-prior leaf-prior))]
       (doseq [[lo hi mean] leaves]
         (let [likelihood (dist/normal mean obs-sd)]
           (doseq [i (range lo hi)]
             (observe likelihood (nth ys i) :id [:y i]))))
       (dec (count leaves))))))

(defn- leaf-log-evidence [ys leaf-sd obs-sd]
  ;; Integrate a Gaussian leaf mean. The marginal covariance of y is
  ;; obs-sd² I + leaf-sd² 11ᵀ.
  (let [n (count ys)
        s2 (* obs-sd obs-sd)
        t2 (* leaf-sd leaf-sd)
        sum (reduce + ys)
        squares (reduce + (map #(* % %) ys))
        adjusted (+ s2 (* n t2))]
    (* -0.5 (+ (* n (Math/log (* 2.0 Math/PI s2)))
               (Math/log (/ adjusted s2))
               (/ (- squares (/ (* t2 sum sum) adjusted)) s2)))))

(defn- log-add [a b] (weights/log-sum-exp [a b]))

(defn- log-masses [ys p leaf-sd obs-sd]
  (let [leaf (leaf-log-evidence ys leaf-sd obs-sd)
        n (count ys)]
    (if (= 1 n)
      {0 leaf}
      (let [mid (quot n 2)
            left (log-masses (subvec ys 0 mid) p leaf-sd obs-sd)
            right (log-masses (subvec ys mid) p leaf-sd obs-sd)]
        (reduce (fn [m [k s]] (update m k #(if % (log-add % s) s)))
                {0 (+ (Math/log1p (- p)) leaf)}
                (for [[l a] left [r b] right]
                  [(inc (+ l r)) (+ (Math/log p) a b)]))))))

(defn- enumerate-tiny [ys p leaf-sd obs-sd]
  ;; Produce a row per tree instead of convolving by count, as a reference
  ;; check on the dynamic program for the smallest data set.
  (let [leaf (leaf-log-evidence ys leaf-sd obs-sd)
        n (count ys)]
    (if (= 1 n)
      [[0 leaf]]
      (let [mid (quot n 2)]
        (cons [0 (+ (Math/log1p (- p)) leaf)]
              (for [[l a] (enumerate-tiny (subvec ys 0 mid) p leaf-sd obs-sd)
                    [r b] (enumerate-tiny (subvec ys mid) p leaf-sd obs-sd)]
                [(inc (+ l r)) (+ (Math/log p) a b)]))))))

(defn- exact [ys p leaf-sd obs-sd]
  (let [masses (log-masses ys p leaf-sd obs-sd)
        logged (mapv masses (range (count ys)))
        log-z (weights/log-sum-exp logged)]
    (when (<= (count ys) 8)
      (let [enumerated (group-by first (enumerate-tiny ys p leaf-sd obs-sd))]
        (doseq [[k log-mass] masses]
          (assert (< (abs (- log-mass (weights/log-sum-exp (map second (enumerated k))))) 1e-10)))))
    {:log-evidence log-z :count-probabilities (mapv #(Math/exp (- % log-z)) logged)}))

(defn- case-data [fixture n]
  (let [{:strs [series split_probability leaf_prior_sd observation_sd]} fixture]
    [(get series (str n)) split_probability leaf_prior_sd observation_sd]))

(defn- run-case [fixture n draws burn executor]
  (let [args (case-data fixture n)
        _ (assert (= n (count (first args))) "Unknown changepoint data size")
        factory #(apply model args)
        kernel (k/single-site-mh-kernel (+ draws burn) {:samples :all :burn burn})
        start (System/nanoTime)
        chains
        (mapv (fn [seed]
                (let [root (sp/world)]
                  (try
                    (sp/with-world root
                      (let [measure (sp/value (infer/kernel-infer factory kernel 1 {:seed seed :executor executor})
                                              180000 nil)]
                        (when-not measure (throw (ex-info "Changepoint chain timed out" {:n n :seed seed})))
                        (mapv m/get-value (m/get-contexts measure))))
                    (finally
                      (sp/release-world! root)
                      (when-not (sp/await-complete root 60000 false)
                        (throw (ex-info "Changepoint caller world did not close" {:n n :seed seed})))))))
              seeds)
        seconds (/ (- (System/nanoTime) start) 1e9)]
    (assert (every? #(= draws (count %)) chains))
    {:n n :seconds seconds :chains chains}))

(defn- summarize [exact trial]
  (let [{:strs [seconds chains]} trial
        draws (vec (mapcat identity chains))
        fs (frequencies draws)
        ps (:count-probabilities exact)
        qs (mapv #(/ (get fs % 0) (double (count draws))) (range (count ps)))
        mean (fn [weights] (reduce + (map-indexed #(* %1 %2) weights)))
        bulk (diagnostics/ess-bulk chains)
        tail (diagnostics/ess-tail chains)
        rhat (diagnostics/rhat chains)]
    {:seconds seconds
     :mean-count (mean qs)
     :exact-mean-count (mean ps)
     :tv (* 0.5 (reduce + (map #(abs (- %1 %2)) ps qs)))
     :visited-counts (count fs)
     :count-change-rate (let [pairs (mapcat #(partition 2 1 %) chains)]
                          (/ (count (remove #(apply = %) pairs)) (double (count pairs))))
     :rhat (when (Double/isFinite rhat) rhat)
     :bulk-ess (when (Double/isFinite bulk) bulk)
     :tail-ess (when (Double/isFinite tail) tail)
     :bulk-ess-per-second (when (Double/isFinite bulk) (/ bulk seconds))}))

(defn compare! [foerster-path gen-path output]
  (let [fixture (json/read-str (slurp data-path))
        foerster (json/read-str (slurp foerster-path))
        gen (json/read-str (slurp gen-path))
        cases #(into (sorted-map) (map (fn [row] [(get row "n") row]) (get % "cases")))]
    (assert (= (select-keys foerster ["draws" "burn" "seeds"])
               (select-keys gen ["draws" "burn" "seeds"])))
    (assert (= (keys (cases foerster)) (keys (cases gen))))
    (let [rows (mapv (fn [[n trial]]
                       (let [reference (apply exact (case-data fixture n))]
                         {:n n :exact reference :foerster (summarize reference trial)
                          :gen (summarize reference ((cases gen) n))}))
                     (cases foerster))]
      (spit output (str (json/write-str rows) "\n"))
      (doseq [row rows] (prn (dissoc row :exact))))))

(defn -main [output & [sizes draws burn]]
  (try
    (let [fixture (json/read-str (slurp data-path))
          sizes (mapv parse-long (str/split (or sizes "8,32,128") #","))
          draws (parse-long (or draws "1500"))
          burn (parse-long (or burn "500"))]
      (with-open [executor (execution/thread-pool-executor {:threads 1})]
        (run-case fixture 8 250 250 executor)
        (let [cases (mapv (fn [n]
                            (println "Foerster changepoints" n)
                            (flush)
                            (run-case fixture n draws burn executor))
                          sizes)]
          (spit output (str (json/write-str {:system "Foerster" :draws draws :burn burn :seeds seeds
                                             :java (System/getProperty "java.version") :cases cases}) "\n")))))
    (finally (shutdown-agents))))
