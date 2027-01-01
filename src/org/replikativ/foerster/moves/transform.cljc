(ns org.replikativ.foerster.moves.transform
  "Numerical operations shared by auxiliary moves and involutions.")

(defn finite-number? [x]
  (and (number? x) #?(:clj (Double/isFinite (double x)) :cljs (js/isFinite x))))

(defn same-value? [a b]
  (cond (and (finite-number? a) (finite-number? b))
        (<= (Math/abs (- (double a) (double b)))
            (* 1e-9 (max 1.0 (Math/abs (double a)) (Math/abs (double b)))))
        (and (map? a) (map? b))
        (and (= (set (keys a)) (set (keys b))) (every? #(same-value? (get a %) (get b %)) (keys a)))
        (and (sequential? a) (sequential? b))
        (and (= (count a) (count b)) (every? true? (map same-value? a b)))
        :else (= a b)))

(defn log-abs-det
  "log |det A| by Gaussian elimination with partial pivoting."
  [rows]
  (let [n (count rows)]
    (loop [a (mapv vec rows) col 0 acc 0.0]
      (if (= col n)
        acc
        (let [pivot (apply max-key #(Math/abs (double (get-in a [% col]))) (range col n))
              a (if (= pivot col) a (assoc a col (a pivot) pivot (a col)))
              p (double (get-in a [col col]))]
          (if (zero? p)
            ##-Inf
            (recur (reduce (fn [a r]
                             (let [f (/ (get-in a [r col]) p)]
                               (assoc a r (mapv - (a r) (mapv #(* f %) (a col))))))
                           a (range (inc col) n))
                   (inc col)
                   (+ acc (Math/log (Math/abs p))))))))))
