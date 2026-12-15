(ns org.replikativ.foerster.ordered-test
  (:require [clojure.test :refer [deftest is]]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.benchmark-test :as b]
            [org.replikativ.foerster.block :as block]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [sample observe factor]]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.foerster.ordered.anf :as anf]
            [org.replikativ.foerster.ordered.conjugacy :as conjugacy]
            [org.replikativ.foerster.ordered.interpreter :as ir]
            [org.replikativ.foerster.random :as random]))

(defn- failure [f]
  (try (f) nil (catch clojure.lang.ExceptionInfo e (ex-data e))))

(deftest semantic-boundaries
  (let [reason (fn [steps result]
                 (:reason (failure #(anf/verify! {:params [] :body [:block steps result]}))))
        ret [:return [:use 0]]
        bind [:bind 0 [:vector []]]]
    (is (= :unbound (reason [] ret)))
    (is (= :duplicate-definition (reason [bind bind] ret)))
    (is (= :missing-parameter (reason [] [:return [:arg 0]])))
    (is (= :invalid-recur (reason [] [:again []])))
    (is (= :invalid-syntax (reason [[:bind 0 [:future-op]]] ret)))
    (is (= :invalid-syntax (reason [[:bind 0 [:vector [[:call 'clojure.core/+ []]]]]] ret)))
    (is (= :unbound (reason [[:bind 1 [:branch [:lit true] [:block [bind] ret] [:block [] ret]]]]
                            [:return [:use 1]])))
    (is (= :invalid-recur
           (reason [[:bind 0 [:loop [[1 [:lit 0]]] [:block [] [:again []]]]]] ret)))
    (is (= :invalid-recur
           (reason [[:bind 0 [:loop [] [:block [[:bind 1 [:branch [:lit true]
                                                          [:block [] [:again []]]
                                                          [:block [] [:return [:lit 1]]]]]]
                                        [:return [:lit nil]]]]]] ret))))
  (let [callback (a/model [f] (f))
        effect (a/model [] (println "must never print"))
        initialized (a/model [] (sample (d/normal 0 1) :id :x :init 0))]
    (doseq [model [callback effect initialized]]
      (is (some? (failure #(anf/prepare model)))))))

(def nested
  (a/model [s]
           (sample (d/normal 0 1) :id :first)
           (observe (d/normal 0 s) (do (sample (d/normal 0 -2) :id :aux) 0.0) :id :y)
           1))

(deftest failures-include-the-same-constructor-and-prefix
  (let [program (anf/prepare nested)]
    (doseq [s [-1 1]]
      (let [events (atom [])
            expected (failure #(b/run-infer 12 (fn [] (nested s))))
            actual (failure #(ir/run program [s] {:choices {:first 0.0}
                                                  :on-event (fn [e] (swap! events conj (:address e)))}))]
        (is (= ::d/invalid-parameters (:type actual)))
        (is (= (if (neg? s) -1 -2) (get-in actual [:parameters :sigma])))
        (is (= (select-keys expected [:type :parameters]) (select-keys actual [:type :parameters])))
        (is (= [:first] @events))))))

(def recurrence
  (a/model [ys]
           (let [x (sample (d/normal 0.0 1.0) :id :x)
                 x (+ x x)
                 z (sample (d/normal x 1.0) :id :z)]
             (loop [i 0 a x b z]
               (if (< i (count ys))
                 (do (observe (d/normal a 1) (nth ys i) :id [:y i])
                     (if (pos? a)
                       (recur (inc i) b a)
                       (recur (inc i) (+ b a) b)))
                 [a b false nil])))))

(deftest compare-to-spindel-traces
  (let [program (anf/prepare recurrence)]
    (doseq [ys [[] [0.5] [1.0 -2.0 3.0]]]
      (let [app (a/application recurrence ys)
            reference (b/run-infer 91 #(infer/infer app {:method :rmh :execution :trace
                                                         :iterations 8 :chains 1 :seed [7 4]}))]
        (doseq [particle (m/get-contexts reference)]
          (let [trace (m/get-trace particle)
                ids (into [:x :z] (map #(vector :y %) (range (count ys))))
                supplied (into {} (for [k [:x :z]] [k (m/site-value particle k)]))
                {:keys [result events joint]} (ir/run program [ys] {:choices supplied})
                scores (mapv #(get-in trace [% :log-prob]) ids)]
            (is (= (m/get-value particle) result))
            (is (= ids (mapv :address events)))
            (is (= scores (mapv :score events)))
            (is (= (reduce + 0.0 scores) joint))))))))

(deftest structured-control
  (let [model (a/model [n]
                       (loop [i 0 acc i]
                         (if (< i n)
                           (recur (inc i) (loop [j 0 a acc]
                                            (if (< j i) (recur (inc j) (+ a j)) a)))
                           acc)))
        program (anf/prepare model)]
    (doseq [n (range 10)]
      (is (= (b/run-infer 12 #(model n)) (:result (ir/run program [n]))))))
  (let [model (a/model [v] (if v false (nth [1] 3)))]
    (is (false? (:result (ir/run (anf/prepare model) [true]))))
    (is (thrown? IndexOutOfBoundsException (ir/run (anf/prepare model) [false]))))
  (let [model (a/model [] (sample (d/normal 0 1) :id :x)
                       (sample (d/normal 0 1) :id :x))]
    (is (= :duplicate-address (:reason (failure #(ir/run (anf/prepare model) [] {:choices {:x 1}})))))))

(deftest stream-and-factor-order
  (let [model (a/model [] (let [x (sample (d/normal 0 1) :id :x)
                                y (sample (d/normal x 2) :id :y)]
                            (factor (* x y))
                            [x y]))
        seeded #(random/with-stream* [2 3] :ordered %)
        run (seeded #(ir/run (anf/prepare model) []))
        [x y] (:result run)]
    (is (= [x y] (seeded #(let [a (d/draw (d/normal 0 1))] [a (d/draw (d/normal a 2))]))))
    (is (= [:sample :sample :factor] (mapv :kind (:events run))))
    (is (= (* x y) (:score (peek (:events run)))))))

(def coins
  (a/model [ys]
           (let [p (sample (d/beta 2 3) :id :p)]
             (loop [i 0]
               (when (< i (count ys))
                 (observe (d/bernoulli p) (nth ys i) :id [:y i])
                 (recur (inc i))))
             p)))

(defn- close? [a b] (< (Math/abs (double (- a b))) 1.0e-9))

(deftest beta-sufficient-statistics
  (let [program (anf/prepare coins)]
    ;; Generate every binary sequence through length five. Compare with
    ;; point-by-point scoring and independent sequential prediction.
    (doseq [n (range 6) bits (range (bit-shift-left 1 n))]
      (let [ys (mapv #(if (bit-test bits %) 1 0) (range n))
            {:keys [posterior log-evidence log-joint observations]} (conjugacy/target program [ys])
            a (+ 2 (reduce + 0 ys))
            b (- (+ n 5) a)
            evidence (reduce (fn [[s a b] y]
                               [(+ s (Math/log (/ (if (= 1 y) a b) (+ a b))))
                                (+ a y) (+ b (- 1 y))]) [0.0 2.0 3.0] ys)]
        (is (= n (count observations)))
        (is (= (d/beta a b) posterior))
        (is (close? (first evidence) log-evidence))
        (doseq [p [0.1 0.35 0.5 0.9]]
          (is (close? (:joint (ir/run program [ys] {:choices {:p p}})) (log-joint p)))
          (let [h 1.0e-6
                gradient (/ (- (log-joint (+ p h)) (log-joint (- p h))) (* 2 h))]
            (is (< (Math/abs (- gradient (- (/ (dec a) p) (/ (dec b) (- 1 p))))) 1.0e-6))))))))

(deftest decline-nonconjugate-uses
  (doseq [model [(a/model [] (let [p (sample (d/beta 2 3) :id :p)]
                               (observe (d/bernoulli (* p p)) 1 :id :y) p))
                 (a/model [] (let [p (sample (d/beta 2 3) :id :p)]
                               (if p (observe (d/bernoulli p) 1 :id :y) nil) p))
                 (a/model [] (let [p (sample (d/beta 2 3) :id :p)] (factor 0.0) p))
                 (a/model [] (let [p (sample (d/beta 2 3) :id :p)] [p]))]]
    (is (some? (failure #(conjugacy/target (anf/prepare model) [])))))
  (is (= :outside-support (-> (failure #(conjugacy/target (anf/prepare coins) [[2]])) :reason))))

(deftest transformed-target-owns-one-jacobian
  (let [{:keys [log-joint]} (conjugacy/target (anf/prepare coins) [[1 0 1]])
        b (block/block {:block/id :p :block/coordinates :constrained
                        :block/latents [{:name :p :shape [] :support [:interval 0 1]}]}
                       {:log-density (fn [^doubles x _] (log-joint (aget x 0)))})
        score (fn [z] ((block/capability b :log-density) (double-array [z]) nil))]
    ;; Beta(4,4) on p becomes proportional to p^4 (1-p)^4 on logit p.
    (doseq [z [-4.0 -0.5 0.0 1.0 4.0]]
      (let [p (/ 1.0 (+ 1.0 (Math/exp (- z))))
            h 1.0e-5
            derivative (/ (- (score (+ z h)) (score (- z h))) (* 2 h))]
        (is (< (Math/abs (- derivative (- 4.0 (* 8.0 p)))) 1.0e-6))))))

(deftest ambiguous-boxed-operations
  (doseq [model [(a/model [] (/ 1.0 0.0))
                 (a/model [] (max 0.0 -0.0))
                 (a/model [] (= ##NaN ##NaN))]]
    (is (= :ambiguous-primitive (:reason (failure #(ir/run (anf/prepare model) [])))))))

(defn- generate-expression [^java.util.Random rng depth]
  (let [child #(generate-expression rng (dec depth))]
    (if (zero? depth)
      (nth '[x 0 1 3] (.nextInt rng 4))
      (case (.nextInt rng 6)
        0 (list '+ (child) (child))
        1 (list 'if (list 'pos? (child)) (child) (child))
        2 (list 'let ['x (child)] (child))
        3 (list 'do (child) (child))
        4 (list 'nth [(child) (child)] (child))
        5 (list 'dec (child))))))

(defn- outcome [f]
  (try [:ok (f)] (catch IndexOutOfBoundsException _ [:bounds])))

(deftest generated-strict-expressions
  ;; Reproducible source programs. Compile the same form once through
  ;; Spindel and once into ANF, then vary bindings and selected branches.
  (let [rng (java.util.Random. 181)]
    (dotimes [_ 24]
      (let [expr (generate-expression rng 3)
            model (binding [*ns* (the-ns 'org.replikativ.foerster.ordered-test)]
                    (eval (list 'a/model '[x] expr)))
            program (anf/prepare model)]
        (doseq [x [-2 0 1 3]]
          (is (= (outcome #(b/run-infer 17 (fn [] (model x))))
                 (outcome #(:result (ir/run program [x]))))
              (pr-str expr x)))))))

(def gaussian
  (a/model [ys scales]
           (let [mu (sample (d/normal -0.5 2.0) :id :mu)]
             (loop [i 0]
               (when (< i (count ys))
                 (observe (d/normal mu (nth scales i)) (nth ys i) :id [:y i])
                 (recur (inc i))))
             mu)))

(deftest heterogeneous-normal-target
  (let [program (anf/prepare gaussian)]
    (doseq [[ys scales :as args] [[[] []] [[2.0] [1.0]] [[0.1 1.5 -1.0] [0.3 1.0 2.0]]]]
      (let [{:keys [family posterior log-joint]} (conjugacy/target program args)
            weights (map #(/ 1.0 (* % %)) scales)
            precision (reduce + 0.25 weights)
            mean (/ (reduce + -0.125 (map * weights ys)) precision)]
        (is (= :normal-mean family))
        (is (close? (:mu posterior) mean))
        (is (close? (:sigma posterior) (Math/sqrt (/ 1.0 precision))))
        (doseq [mu [-10.0 -0.3 0.0 1.0 5.0]]
          (is (close? (:joint (ir/run program args {:choices {:mu mu}})) (log-joint mu))))))
    (is (= ::d/invalid-parameters
           (:type (failure #(conjugacy/target program [[1.0] [-1.0]]))))))
  (let [indirect (a/model [] (let [p (sample (d/normal 0 1) :id :p)]
                               (observe (d/normal p p) 1.0 :id :y)
                               p))]
    (is (= :parameter-escape
           (:reason (failure #(conjugacy/target (anf/prepare indirect) [])))))))
