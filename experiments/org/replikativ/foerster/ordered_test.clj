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
            [org.replikativ.foerster.ordered.numeric :as numeric]
            [org.replikativ.foerster.ordered.residual :as residual]
            [org.replikativ.foerster.ordered.regions :as regions]
            [org.replikativ.spindel.core :as sp]
            [org.replikativ.foerster.ordered.score :as score]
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
  (let [program (anf/prepare recurrence) lowered (score/lower program)]
    (doseq [ys [[] [0.5] [1.0 -2.0 3.0]]]
      (let [app (a/application recurrence ys)
            reference (b/run-infer 91 #(infer/infer app {:method :rmh :execution :trace
                                                         :iterations 8 :chains 1 :seed [7 4]}))]
        (doseq [particle (m/get-contexts reference)]
          (let [trace (m/get-trace particle)
                ids (into [:x :z] (map #(vector :y %) (range (count ys))))
                supplied (into {} (for [k [:x :z]] [k (m/site-value particle k)]))
                {:keys [result events joint]} (ir/run program [ys] {:choices supplied})
                residual (score/evaluate lowered [ys] supplied)
                scores (mapv #(get-in trace [% :log-prob]) ids)]
            (is (= (m/get-value particle) result))
            (is (= ids (mapv :address events)))
            (is (= result (:result residual)))
            (is (= joint (:joint residual)))
            (is (= (mapv #(dissoc % :law) events) (:events residual)))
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

(def hierarchical
  (a/model [ys scales]
           (let [mu (sample (d/normal 0 10) :id :mu)
                 x (sample (d/normal mu 1) :id :x)]
             (loop [i 0]
               (when (< i (count ys))
                 (observe (d/normal x (nth scales i)) (nth ys i) :id [:y i])
                 (recur (inc i))))
             [mu x])))

(deftest integrate-one-choice
  (let [program (anf/prepare hierarchical)
        reduced (score/lower program :x)
        score-at (fn [mu y]
                   (score/evaluate reduced [[y] [2.0]] {:mu mu}))]
    (doseq [mu [-2.0 0.1 1.0] y [-0.7 0.5 3.0]]
      (let [{:keys [joint posterior events]} (score-at mu y)
            h 1.0e-5
            gradient (/ (- (:joint (score-at (+ mu h) y)) (:joint (score-at (- mu h) y))) (* 2 h))]
        (is (= [:sample :predictive] (mapv :kind events)))
        (is (close? joint (+ (d/logpdf (d/normal 0 10) mu)
                             (d/logpdf (d/normal mu (Math/sqrt 5.0)) y))))
        (is (close? (:mu posterior) (/ (+ (* 4 mu) y) 5)))
        (is (close? (:sigma posterior) (Math/sqrt 0.8)))
        (is (close? gradient (+ (/ (- mu) 100.0) (/ (- y mu) 5.0))))))
    (doseq [args [[[] []] [[0.4] [2.0]] [[-1.0 1.2 0.2] [0.5 1.0 3.0]]]
            mu [-0.3 1.4]]
      (let [{:keys [posterior joint reconstruct] :as marginal}
            (score/evaluate reduced args {:mu mu})]
        (doseq [x [-1.0 0.25 2.0]]
          (let [{:keys [result choices]} (reconstruct x)
                original (ir/run program args {:choices choices})]
            (is (= [mu x] result (:result original)))
            (is (= {:mu mu :x x} choices))
            (is (close? (:joint original) (+ joint (d/logpdf posterior x))))))
        (let [seeded #(random/with-stream* [1 3] :restore %)]
          (is (= (reconstruct (seeded #(d/draw posterior)))
                 (seeded #(score/reconstruct marginal)))))))
    (let [n 1500
          result (score/evaluate reduced [(vec (repeat n 0.5)) (vec (repeat n 2.0))] {:mu 0.0})]
      (is (= (inc n) (count (:events result))))
      (is (close? (get-in result [:posterior :sigma]) (Math/sqrt (/ 1.0 (+ 1.0 (/ n 4)))))))))

(deftest retain-dependent-choices-and-factors
  (let [model (a/model []
                       (let [mu (sample (d/normal 0 1) :id :mu)
                             x (sample (d/normal mu 2) :id :x)
                             z (sample (d/normal x 3) :id :z)]
                         (factor (- (* z z)))
                         (observe (d/normal z 1) 0 :id :other)
                         [mu [x z]]))
        program (anf/prepare model)
        reduced (score/lower program :x)
        {:keys [events joint posterior reconstruct]}
        (score/evaluate reduced [] {:mu 0.25 :z 0.5})
        {:keys [choices result]} (reconstruct 0.75)
        original (ir/run program [] {:choices choices})]
    (is (= [:sample :predictive :factor :observe] (mapv :kind events)))
    (is (= [0.25 [0.75 0.5]] result (:result original)))
    (is (close? (:joint original) (+ joint (d/logpdf posterior 0.75))))))

(deftest residual-score-boundaries
  (let [program (anf/prepare nested)]
    (doseq [s [-1 1]]
      (let [run #(score/evaluate (score/lower program) [s] {:first 0.0})]
        (is (= (if (neg? s) -1 -2) (get-in (failure run) [:parameters :sigma]))))))
  (let [model (a/model [flag] (let [x (sample (d/normal 0 1) :id :x)]
                                (if flag (observe (d/normal x 1) 2 :id :ok)
                                    (factor x))
                                x))
        reduced (score/lower (anf/prepare model) :x)]
    (is (= :parameter-escape (:reason (failure #(score/evaluate reduced [false] {})))))
    (is (close? (:joint (score/evaluate reduced [true] {}))
                (d/logpdf (d/normal 0 (Math/sqrt 2.0)) 2))))
  (let [model (a/model [] (let [x (sample (d/normal 0 1) :id :x)]
                            (if (pos? x) x 0)))
        program (anf/prepare model)
        reduced (score/lower program :x)]
    (is (= :parameter-escape (:reason (failure #(score/evaluate reduced [] {})))))
    (is (= :eliminated-choice (:reason (failure #(score/evaluate reduced [] {:x 0.3})))))
    (is (= :missing-choice (:reason (failure #(score/evaluate (score/lower program) [] {})))))
    (is (= :unknown-root (:reason (failure #(score/lower program :missing)))))
    (is (= :invalid-syntax (:reason (failure #(anf/verify! (assoc program :dialect :score))))))
    (is (= :invalid-syntax (:reason (failure #(anf/verify! (dissoc reduced :dialect)))))))
  (let [model (a/model [flag] (if flag (sample (d/normal 0 1) :id :x) 1))]
    (is (= :nonunique-root (:reason (failure #(score/lower (anf/prepare model) :x)))))))

(deftest beta-rule-applies-to-a-retained-hyperparameter
  (let [model (a/model [ys]
                       (let [a (sample (d/exponential 1) :id :a)
                             p (sample (d/beta a 3) :id :p)]
                         (loop [i 0]
                           (when (< i (count ys))
                             (observe (d/bernoulli p) (nth ys i) :id [:y i])
                             (recur (inc i))))
                         [a p]))
        program (anf/prepare model)
        reduced (score/lower program :p)]
    (doseq [a [0.5 1.0 5.0] p [0.2 0.9]]
      (let [args [[0 1 0 1]]
            {:keys [posterior joint]} (score/evaluate reduced args {:a a})
            original (ir/run program args {:choices {:a a :p p}})]
        (is (= (d/beta (+ a 2) 5) posterior))
        (is (close? (:joint original) (+ joint (d/logpdf posterior p))))))))

(deftest score-invariants-and-scalar-projection
  (let [program (anf/prepare hierarchical)
        full (score/lower program)
        marginal (score/lower program :x)
        args [[2.0 0.0] [1.5 0.2]]]
    (doseq [[plan choices] [[full {:mu 1.0 :x 0.0}] [marginal {:mu 1.0}]]]
      (is (= (:joint (score/evaluate plan args choices)) (score/joint plan args choices))))
    (is (= :unused-choices (:reason (failure #(score/joint marginal args {:mu 1 :stale 2})))))
    (is (= :missing-integration (:reason (failure #(anf/verify! (assoc full :eliminate :x))))))
    (is (= :unexpected-integration (:reason (failure #(anf/verify! (dissoc marginal :eliminate))))))
    (let [corrupt (update-in full [:body 1] (fn [steps] (into (subvec steps 0 2) (subvec steps 3))))]
      (is (= :unscored-lookup (:reason (failure #(anf/verify! corrupt))))))))

(deftest dynamic-choice-layout
  (let [model (a/model [n]
                       (loop [i 0 xs []]
                         (if (< i n)
                           (let [x (sample (d/normal i 1) :id [:x i])]
                             (recur (inc i) (conj xs x)))
                           xs)))
        program (anf/prepare model)
        lowered (score/lower program)]
    (doseq [n [0 1 3 11]]
      (let [choices (into {} (for [i (range n)] [[:x i] (* 0.25 i)]))
            expected (ir/run program [n] {:choices choices})
            actual (score/evaluate lowered [n] choices)]
        (is (= (:result expected) (:result actual)))
        (is (= (:joint expected) (:joint actual)))
        (is (= (mapv :address (:events expected)) (mapv :address (:events actual))))))))

(def affine-hierarchy
  (a/model [xs ys]
           (let [a (sample (d/normal 0 2) :id :a)
                 b (sample (d/normal a 1) :id :b)
                 x (sample (d/normal (+ a (* 1.5 b)) 0.7) :id :x)]
             (factor -0.1)
             (loop [i 0]
               (when (< i (count ys))
                 (observe (d/normal x 0.6) (nth ys i) :id [:y i])
                 (observe (d/normal (- a (/ (* b (nth xs i)) 2.0)) 1.5) 0.2 :id [:z i])
                 (recur (inc i))))
             [a b x])))

(deftest specialize-numerical-regions
  (doseq [elim [nil :x]]
    (let [plan (score/lower (anf/prepare affine-hierarchy) elim)
          empty-region (numeric/specialize plan [[] []])]
      (doseq [data [[[] []] [[3.0] [0.5]] [[0.2 1.5 -0.3] [-2.0 0.0 1.5]]]]
        (let [{:keys [body addresses] :as region} (numeric/specialize plan data)]
          (is (= (if elim [:a :b] [:a :b :x]) addresses))
          (is (= (:body empty-region) body))
          (doseq [a [-1.2 0.0 0.4] b [-0.8 0.0 1.5]]
            (let [theta (cond-> [a b] (not elim) (conj 0.2))]
              (is (close? (score/joint plan data (zipmap addresses theta))
                          (numeric/interpret region theta))))))))))

(deftest numerical-region-rejections
  (doseq [model [(a/model [] (let [mu (sample (d/normal 0 1) :id :mu)]
                               (observe (d/normal (* mu mu) 1) 1 :id :y)))
                 (a/model [] (let [s (sample (d/normal 0 1) :id :s)]
                               (observe (d/normal 0 s) 1 :id :y)))
                 (a/model [] (let [x (sample (d/normal 0 1) :id :x)]
                               (if (pos? x) 1 0)))
                 (a/model [] (sample (d/exponential 1) :id :x))]]
    (let [plan (score/lower (anf/prepare model))]
      (is (some? (failure #(numeric/specialize plan []))))))
  (let [plan (score/lower (anf/prepare hierarchical) :x)
        region (numeric/specialize plan [[0.5] [1.5]])]
    (is (= ::d/invalid-parameters (:type (failure #(numeric/specialize plan [[0.5] [-1.0]])))))
    (doseq [[field x reason] [[:body [:ordered-sum [:column 18]] :invalid-column]
                              [:body [:ordered-sum [:theta 1]] :invalid-coordinate]
                              [:body [:ordered-sum [:future-op]] :invalid-syntax]
                              [:size 999 :invalid-layout]]]
      (is (= reason (:reason (failure #(numeric/verify! (assoc region field x)))))))))

(deftest signed-zero-through-typed-arithmetic
  (is (= Long/MIN_VALUE
         (Double/doubleToRawLongBits (ir/invoke-core 'clojure.core// [-0.0 2.0]))))
  (is (= :ambiguous-primitive
         (:reason (failure #(ir/invoke-core 'clojure.core/- [-0.0 0]))))))

(deftest retained-child-updates-the-numerical-conditional
  (let [model (a/model []
                       (let [u (sample (d/normal 0 1) :id :u)
                             x (sample (d/normal u 1) :id :x)
                             v (sample (d/normal x 2) :id :v)]
                         (observe (d/normal x 0.3) 1.0 :id :y)
                         [u x v]))
        plan (score/lower (anf/prepare model) :x)
        region (numeric/specialize plan [])]
    (is (= [:u :v] (:addresses region)))
    (doseq [u [0.1 1.2] v [-0.4 0.3]]
      (is (close? (score/joint plan [] {:u u :v v}) (numeric/interpret region [u v]))))))

(deftest residual-score-segments
  (let [model (a/model [ys]
                       (let [x (sample (d/cauchy 0.0 2.0) :id :x)
                             s (+ 0.1 (* x x))]
                         (loop [i 0]
                           (when (< i (count ys))
                             (observe (d/normal (* x x) s) (nth ys i) :id [:y i])
                             (recur (inc i))))
                         (observe (d/bernoulli-logit x) 0 :id :negative)
                         x))
        plan (score/lower (anf/prepare model))]
    (doseq [ys [[] [0.1] [1.0 1.0 1.0] [-0.2 0.3 0.1]]
            :let [segments (residual/specialize plan [ys])]]
      (is (= (if (seq ys) [1 (count ys) 1] [1 1]) (mapv :size segments)))
      (doseq [x [-1000.0 -1.0 0.0 0.3 1000.0]]
        (is (close? (score/joint plan [ys] {:x x})
                    (reduce + (map #(numeric/interpret % [x]) segments))))))))

(deftest residual-refusals
  (doseq [[reason model]
          [[:unproven-scale (a/model [] (let [x (sample (d/normal 0 1) :id :x)]
                                          (d/normal 0 (* x x)) x))]
           [:unsafe-division (a/model [] (let [x (sample (d/normal 0 1) :id :x)] (/ 1.0 x) x))]
           [:unsupported-call (a/model [] (let [x (sample (d/normal 0 1) :id :x)]
                                            (if (< x 0) x 1.0)))]
           [:expected-binary-observation (a/model [] (sample (d/bernoulli-logit 0.0) :id :x))]]]
    (is (= reason (:reason (failure #(residual/specialize (score/lower (anf/prepare model)) [])))))))

(def mixed-task
  (a/model [counter ys]
           (sp/await (sp/task (swap! counter inc)))
           (let [x (sample (d/normal 0 1) :id :x)]
             (loop [i 0]
               (when (< i (count ys))
                 (observe (d/normal x 2) (nth ys i) :id [:y i])
                 (recur (inc i))))
             (sp/await (sp/task (swap! counter inc)))
             (let [z (sample (d/cauchy 0 1) :id :z)]
               (observe (d/normal z 1) 0.75 :id :last)
               (sp/await (sp/task [x z]))))))

(deftest discover-without-executing
  (let [counter (atom 0)
        result (regions/bind (a/application mixed-task counter [2.0 1.0]))
        [left right] (filter #(= :numerical (:kind %)) result)]
    (is (= [:boundary :numerical :boundary :numerical :boundary] (mapv :kind result)))
    (is (= [[:arg 1]] (get-in left [:score :params])))
    (is (= [] (get-in right [:score :params])))
    (is (= [1 2] (mapv :size (:segments left))))
    (is (= 0 @counter))))

(def shadow-task
  (a/model [y]
           (let [y (sp/await (sp/task (+ y 2.0)))
                 x (sample (d/normal y 1) :id :x)]
             (observe (d/normal x 1) y :id :obs)
             x)))

(deftest local-snapshots-are-explicit
  (let [app (a/application shadow-task 1.0)
        [_ pending] (regions/bind app)
        [slot] (:missing pending)
        [_ bound] (regions/bind app {slot 3.0})]
    (is (= :missing-snapshot (:reason pending)))
    (is (= :local (first slot)))
    (is (= 'y (last slot)))
    (is (= :numerical (:kind bound)))
    (is (close? (* 2 (d/logpdf (d/normal 3.0 1) 0.7))
                (reduce + (map #(numeric/interpret % [0.7]) (:segments bound)))))
    (is (= :opaque-input (:reason (second (regions/bind app {slot (atom 3.0)})))))))

(def mixed-refusal
  (a/model []
           (let [x (sample (d/normal 0 1) :id :x)]
             (observe (d/normal 0 x) 1.0 :id :y)
             (sp/await (sp/task x))
             (sample (d/normal 0 1) :id :z))))

(deftest independent-region-refusal
  (let [result (regions/bind (a/application mixed-refusal))]
    (is (= [:ordinary :boundary :numerical] (mapv :kind result)))
    (is (= :unproven-scale (:reason (first result))))))

(def branch-task
  (a/model [gate]
           (if gate
             (sp/await (sp/task (sample (d/normal 0 1) :id :inside)))
             (sample (d/normal 0 1) :id :other))
           (sample (d/normal 0 1) :id :outside)))

(deftest indivisible-control-flow
  (doseq [gate [true false]]
    (let [[fence region] (regions/bind (a/application branch-task gate))]
      (is (= [:boundary :if] ((juxt :kind :op) fence)))
      (is (= [:outside] (-> region :segments first :addresses)))
      (is (empty? (get-in region [:score :params]))))))

(def long-loop-task
  (a/model [limit]
           (let [x (sample (d/normal 0 1) :id :x)]
             (loop [i 0]
               (when (< i limit) (recur (inc i))))
             x)))

(deftest bounded-region-inspection
  (let [plan (score/lower (anf/prepare long-loop-task))]
    (is (= :loop-budget (:reason (failure #(residual/specialize plan [20] 10)))))
    (is (= 1 (count (residual/specialize plan [9] 10)))))
  (is (= :opaque-factory (:reason (failure #(regions/bind (fn [] (throw (Exception.)))))))))

(defn- check-residual [model inputs points]
  (let [program (score/lower (anf/prepare model))
        regions (residual/specialize program inputs 10000)
        coords (:addresses (first regions))]
    (doseq [theta points]
      (let [reference (score/joint program inputs (zipmap coords theta))
            actual (numeric/interpret-series regions theta)]
        (is (< (abs (- reference actual)) (* 1.0e-10 (max 1.0 (abs reference)))))))
    coords))

(def indexed-effects
  (a/model [groups]
           (let [mu (sample (d/normal 0 1) :id :mu)
                 slopes (loop [i 0 xs []]
                          (if (< i 3)
                            (recur (inc i) (conj xs (sample (d/normal mu 0.3) :id [:b i])))
                            xs))]
             (loop [i 0]
               (when (< i (count groups))
                 (observe (d/binomial-logit 10 (nth slopes (nth groups i))) i :id [:y i])
                 (recur (inc i))))
             (count slopes))))

(deftest hierarchical-gathers
  (doseq [groups [[] [2 0 2 1] [1 1 1 1] [0 1 2 0]]]
    (is (= [:mu [:b 0] [:b 1] [:b 2]]
           (check-residual indexed-effects [groups]
                           [[0.1 0.2 -0.3 0.4] [1.0 -1000.0 1000.0 0.0]]))))
  (doseq [index [-1 3 1.5 4294967296]]
    (is (= :invalid-index
           (:reason (failure #(check-residual indexed-effects [[index]] [])))))))

(def count-mixture
  (a/model [ys p]
           (let [z (sample (d/normal 0 1) :id :z)
                 law (d/zero-inflated p (d/poisson (Math/exp z)))]
             (loop [i 0]
               (when (< i (count ys))
                 (observe law (nth ys i) :id [:count i])
                 (recur (inc i))))
             z)))

(deftest count-laws-and-extreme-logits
  (doseq [p [1.0e-14 0.5 0.99999999999]]
    (check-residual count-mixture [[0 3 1 0 0 100] p] [[-30.0] [-1.0] [0.0] [12.0]]))
  (let [m (a/model [n y]
                   (let [x (sample (d/normal 0 1) :id :x)]
                     (observe (d/binomial-logit n x) y :id :y) x))]
    (doseq [inputs [[0 0] [3.0 0] [100 100] [100 21]]]
      (check-residual m inputs [[-1000.0] [-0.1] [0.0] [0.1] [1000.0]]))
    (doseq [inputs [[1 -1] [-1 0] [1 2] [2 1.5] [1.5 0] [1 ##Inf]]]
      (is (failure #(check-residual m inputs []))))))

(deftest nonlinear-sensor
  (let [m (a/model [y]
                   (let [x (sample (d/normal 0 1) :id :x)
                         mu (Math/tanh (+ (Math/sin x) (Math/cos x)))]
                     (observe (d/log-normal mu (Math/exp x)) y :id :reading) x))]
    (check-residual m [1.2] [[-4.0] [0.0] [2.5]])
    (doseq [y [0.0 -1.0 ##Inf]]
      (is (failure #(check-residual m [y] []))))))

(deftest discrete-latents-and-dynamic-indices-remain-outside-the-real-score
  (doseq [m [(a/model [] (sample (d/binomial-logit 10 0.1) :id :k))
             (a/model [] (sample (d/poisson 2.0) :id :k))
             (a/model [] (sample (d/log-normal 0.0 1.0) :id :x))
             (a/model [] (let [x (sample (d/normal 0 1) :id :x)]
                           (nth [x x] x)))
             (a/model [] (let [x (sample (d/normal 0 1) :id :x)]
                           (observe (d/poisson x) 0 :id :y) x))]]
    (is (failure #(check-residual m [] [])))))

(deftest constructors-are-strict-even-when-their-results-are-discarded
  (let [m (a/model []
                   (let [z (sample (d/normal 0 1) :id :z)
                         rate (Math/exp z)
                         _ (d/poisson rate)]
                     (observe (d/poisson rate) 2 :id :observed)
                     z))]
    (is (= :unused-constructor (:reason (failure #(check-residual m [] [])))))))

(deftest exponential-waiting-times
  (let [m (a/model [t]
                   (let [x (sample (d/normal 0 1) :id :x)]
                     (observe (d/exponential (Math/exp x)) t :id :time)
                     x))]
    (doseq [t [0.0 0.7 5.0]]
      (check-residual m [t] [[-30.0] [0.0] [10.0]]))
    (is (= :outside-support (:reason (failure #(check-residual m [-1] [])))))))

(deftest randomized-repeated-and-missing-groups
  (let [rng (java.util.Random. 77103)]
    (dotimes [_ 80]
      (let [n (.nextInt rng 11)
            groups (vec (repeatedly n #(.nextInt rng 3)))
            point #(vec (repeatedly 4 (fn [] (* 4.0 (.nextGaussian rng)))))]
        (check-residual indexed-effects [groups] [(point) (point)])))))

(deftest count-constants-require-standard-log-gamma
  (let [called? (atom false)]
    (with-redefs [d/lgamma (fn [_] (reset! called? true) 0.0)]
      (is (= :nonstandard-lgamma
             (:reason (failure #(check-residual count-mixture [[0] 0.2] [])))))
      (is (not @called?)))))

(deftest censored-survival-requires-tail-semantics
  ;; The mathematically equivalent -pow(t / scale, shape) can be finite
  ;; where the current reference CDF rounds to one.
  (let [m (a/model []
                   (let [x (sample (d/normal 0 1) :id :x)]
                     (observe (d/censored (d/weibull 2.0 (Math/exp x)) 0.0 1.5) 1.5 :id :y)
                     x))]
    (is (= :unsupported-law (:reason (failure #(check-residual m [] [])))))
    (is (Double/isFinite (- (Math/pow (/ 1.5 (Math/exp -2.0)) 2.0))))))
