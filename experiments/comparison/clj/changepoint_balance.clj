(load-file "experiments/comparison/clj/changepoint.clj")
(require '[clojure.data.json :as json]
         '[org.replikativ.foerster.dist :as dist])

(defn frontiers [node lo hi]
  (let [m {:means {node [lo hi]} :flags (if (> (- hi lo) 1) {node false} {})}]
    (if (= (inc lo) hi)
      [m]
      (let [mid (quot (+ lo hi) 2)]
        (cons m (for [l (frontiers (* 2 node) lo mid)
                      r (frontiers (inc (* 2 node)) mid hi)]
                  {:means (merge (:means l) (:means r))
                   :flags (assoc (merge (:flags l) (:flags r)) node true)}))))))

(defn choices-of [{:keys [means flags]}]
  (into (into {} (map (fn [[node flag]] [[:split node] flag])) flags)
        (map (fn [node] [[:mean node] (- 0.3 (/ node 17.0))]))
        (keys means)))

(defn reconstruct [old {:keys [choices removed]}]
  (into (apply dissoc old removed) choices))

(let [args (ns-resolve 'comparison.changepoint 'case-data)
      conditional (ns-resolve 'comparison.changepoint 'leaf-conditionals)
      eligible (ns-resolve 'comparison.changepoint 'eligible)
      proposal (ns-resolve 'comparison.changepoint 'split-merge)
      leaf-evidence (ns-resolve 'comparison.changepoint 'leaf-log-evidence)
      path "experiments/comparison/data/changepoint.json"
      [ys p tau sigma] (args (json/read-str (slurp path)) 8)
      laws (conditional ys tau sigma)
      {:keys [involution log-q]} (proposal ys tau sigma true)
      shapes (frontiers 1 0 8)
      by-flags (into {} (map (juxt :flags identity)) shapes)
      logp (fn [shape x-or-nil]
             (+ (reduce + (map #(Math/log (if % p (- 1.0 p))) (vals (:flags shape))))
                (reduce + (for [[node [lo hi]] (:means shape)
                                :let [data (subvec ys lo hi)]]
                            (if x-or-nil
                              (let [mean (get x-or-nil [:mean node])]
                                (+ (dist/logpdf (dist/normal 0.0 tau) mean)
                                   (reduce + (map #(dist/logpdf (dist/normal mean sigma) %) data))))
                              (leaf-evidence data tau sigma))))))
      errors
      (for [shape shapes
            :let [x (choices-of shape) shown (eligible laws x)]
            [kind node] (concat (:leaves shown) (:topology shown))
            :let [u [kind node (if (= :split kind) [0.113 -0.539] [0.721])]
                  result (involution x u)
                  next (reconstruct x result)
                  inverted (involution next (:aux result))
                  restored (reconstruct next inverted)
                  flags (into {} (for [[[kind node] value] next :when (= kind :split)] [node value]))
                  shape' (get by-flags flags)
                  ratio (+ (- (logp shape' next) (logp shape x))
                           (- (log-q next (:aux result)) (log-q x u)))
                  expected (if (= :refresh kind) 0.0
                               (+ (- (logp shape' nil) (logp shape nil))
                                  (Math/log (/ (count (:topology shown))
                                               (count (:topology (eligible laws next)))))))]]
        (do (assert (= (set (keys next)) (set (keys (choices-of shape')))))
            (assert (= restored x))
            (assert (= (:aux inverted) u))
            (abs (- ratio expected))))
      max-error (reduce max errors)
      result {:trees (count shapes) :checks (count errors) :max-log-ratio-error max-error}
      output (first *command-line-args*)]
  (assert (< max-error 1e-9))
  (prn result)
  (when output (spit output (str (json/write-str result) "\n"))))
(shutdown-agents)
