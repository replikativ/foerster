(ns org.replikativ.foerster.terminal-compiler-test
  (:require [clojure.test :refer [deftest is testing]]
            [org.replikativ.foerster.analysis :as analysis]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.effects :refer [observe sample]]
            [org.replikativ.foerster.inference.smc :as smc]
            [org.replikativ.foerster.measure :as measure]
            [org.replikativ.foerster.moves.involutive :as involutive]
            [org.replikativ.foerster.moves.kernel :as kernel]
            [org.replikativ.foerster.runtime.async :as async]
            [org.replikativ.foerster.runtime.gfi :as gfi]
            [org.replikativ.foerster.runtime.region :as region]
            [org.replikativ.foerster.runtime.trace :as trace]
            [org.replikativ.foerster.terminal-compiler :as compiler]
            [org.replikativ.spindel.core :as sp]
            [org.replikativ.spindel.savepoint :as savepoint]))

(defn- compile-model [form compiled?]
  (binding [*ns* (the-ns 'org.replikativ.foerster.terminal-compiler-test)]
    (when compiled? (compiler/install!))
    (try (eval form)
         (finally (analysis/register-terminal-compiler! nil)))))

(defn- await-op [op]
  (let [result (promise)]
    ((async/op-of op) #(deliver result [:ok %]) #(deliver result [:error %]))
    (let [[status v] (deref result 15000 [:timeout])]
      (case status :ok v :error (throw v)
            (throw (ex-info "Region test timed out" {}))))))

(defn- in-session [f]
  (let [w (sp/world)
        s (savepoint/open! w {:seed [31 11]})]
    (try
      (f w s)
      (finally
        (await-op (savepoint/close-op s))
        (sp/release-world! w)
        (is (sp/await-complete w 15000 false))))))

(def branch-source
  '(analysis/model []
                   (letfn [(draw-node [n]
                             (sp/task
                              (if (zero? n)
                                (sample (dist/normal 0.0 1.0) :id :leaf)
                                (sp/await (draw-node (dec n))))))
                           (read-values [x]
                             (sp/task
                              (doseq [i (range 4)]
                                (observe (dist/normal x 1.0) 0.0 :id [:y i]))))]
                     (let [split? (sample (dist/flip 0.45) :id :split :init false)
                           x (if split? (sp/await (draw-node 3)) 0.0)]
                       (sp/await (read-values x))
                       [split? x]))))

(defn- initial [s model]
  (await-op (trace/run s model (trace/policy {:init? true}) {::trace/regions? true :anchor? trace/anchor?})))

(defn- replay [t target forced opts]
  (await-op (trace/reexecute t #{target}
                             (trace/policy {:keep? true :constraints forced})
                             (merge {::trace/regions? true ::trace/proposal-summary? true :seed [42 13]} opts))))

(defn- pointwise [t]
  {:result (:trace/result t) :score (trace/log-joint t) :points (trace/legacy-trace t)
   :values (trace/choices t) :weight (trace/log-weight t)
   :order (mapv :address (trace/entries t))
   :sites (mapv (juxt :address #(get-in % [:payload :site])) (trace/entries t))})

(deftest detached-region-matches-world-replay-across-branch-changes
  (let [model (compile-model branch-source true)]
    (in-session
     (fn [world session]
       (let [t (initial session model)
             detached (replay t :split {:split true} {})
             forked (with-redefs [region/candidate (constantly nil)] (replay t :split {:split true} {}))
             ordinary (replay t :split {:split true} {::trace/regions? false})]
         (is (region/terminal? t))
         (is (= [false 0.0] (:trace/result t)))
         (is (identical? world (:trace/world detached)))
         (is (some? (region/pending-seed detached)))
         (is (not (identical? world (:trace/world forked))))
         (is (= 1 (count (keep :savepoint (vals (:trace/entries detached))))))
         (is (= (pointwise detached) (pointwise forked) (pointwise ordinary)))
         (is (contains? (trace/choices detached) :leaf))
         (let [accepted (region/accept! detached)
               refreshed (replay accepted :leaf {} {})
               removed (replay accepted :split {:split false} {})
               first-site (replay accepted :split {:split true} {:until (constantly true)})
               parked (replay accepted :split {:split true}
                              {:until #(= [:y 1] (:savepoint/address %))})]
           (is (nil? (region/pending-seed accepted)))
           (is (some? (region/pending-seed refreshed)))
           (is (not (contains? (trace/choices removed) :leaf)))
           (is (= :split (get-in first-site [:trace/pending :savepoint/address])))
           (is (= [:y 1] (get-in parked [:trace/pending :savepoint/address]))))
         (trace/release-against! forked t))))))

(deftest generative-edits-cross-the-compiled-region-boundary
  ;; A GFI caller may retain both traces. Make a branch appear and then
  ;; disappear, checking the reverse assignment and both weight identities.
  (let [exercise
        (fn [compiled?]
          (let [model (compile-model branch-source compiled?)]
            (in-session
             (fn [_ session]
               (let [base (initial session model)
                     before (pointwise base)
                     added (await-op (gfi/update base {:split true :leaf 0.75}))
                     expanded (:trace added)
                     removed (await-op (gfi/update expanded {:split false}))
                     regenerated (await-op (gfi/regenerate expanded #{:leaf}))
                     y (second (:trace/result (:trace regenerated)))]
                 (is (= compiled? (region/terminal? base)))
                 (is (= before (pointwise base)))
                 (is (= [true 0.75] (:trace/result expanded)))
                 (is (= [false 0.0] (:trace/result (:trace removed))))
                 (is (= {:split false} (:discard added)))
                 (is (= {:split true :leaf 0.75} (:discard removed)))
                 (is (< (abs (+ (:weight added) (:weight removed))) 1e-10))
                 ;; Prior regeneration cancels the leaf prior. Four observed
                 ;; zeros contribute the entire Normal likelihood difference.
                 (is (< (abs (- (:weight regenerated) (* 2.0 (- (* 0.75 0.75) (* y y))))) 1e-10))
                 (mapv #(update % :trace pointwise) [added removed]))))))]
    (is (= (exercise false) (exercise true)))))

(defn- async-prefix [runs]
  (sp/task (sp/sleep 1) (swap! runs inc) 0.5))

(deftest weighted-index-choices-and-scores-match-world-replay
  (let [model (compile-model
               '(analysis/model []
                                (let [two? (sample (dist/flip 0.5) :id :two :init false)
                                      z (if two? (sample (dist/discrete [0.0 1.0]) :id :z) 0)]
                                  (observe (dist/discrete (if two? [2.0 1.0] [1.0 2.0])) 0 :id :y)
                                  z))
               true)]
    (in-session
     (fn [_ session]
       (let [initial (initial session model)
             detached (replay initial :two {:two true} {})
             forked (with-redefs [region/candidate (constantly nil)]
                      (replay initial :two {:two true} {}))]
         (is (some? (region/pending-seed detached)))
         (is (= (pointwise detached) (pointwise forked)))
         (is (= 1 (:trace/result detached)))
         (is (< (abs (- (Math/log (/ 2.0 3.0))
                        (get-in (trace/legacy-trace detached) [:y :log-prob])))
                1e-12))
         (trace/release-against! forked initial))))))

(deftest mixed-prefix-is-retained-while-region-replays
  (let [model (compile-model
               '(analysis/model [prefix-runs]
                                (let [mu (sp/await (async-prefix prefix-runs))
                                      x (sample (dist/flip 0.5) :id :x :init false)]
                                  (observe (dist/normal mu 1.0) 0.25 :id :y)
                                  [x mu]))
               true)
        prefix (atom 0)]
    (in-session
     (fn [_ session]
       (let [t (initial session #(model prefix))
             candidate (replay t :x {:x true} {})]
         (is (region/terminal? t))
         (is (= 1 @prefix))
         (is (some? (region/pending-seed candidate)))
         (is (= [true 0.5] (:trace/result candidate))))))))

(defn- mixed-run [model detached?]
  (let [world (sp/world)
        visited (atom [])
        ratios (atom [])
        next-move (atom [:local :route :local :route :local])
        native (atom 0)
        offer region/candidate
        spec {:propose (fn [_] (let [[before _] (swap-vals! next-move next)]
                                 {:aux (first before) :log-q 0.0}))
              :log-q (constantly 0.0)
              :involution (fn [choices address]
                            {:choices {address (not (choices address))} :aux address :log-jacobian 0.0})
              :check? true}]
    (try
      (let [posterior
            (with-redefs [region/candidate (fn [& args]
                                             (when detached?
                                               (when-let [candidate (apply offer args)]
                                                 (swap! native inc)
                                                 candidate)))
                          involutive/accept? (fn [ratio _]
                                               (swap! ratios conj ratio)
                                               ;; The second upstream edit is deliberately rejected.
                                               (not= 4 (count @ratios)))]
              (sp/with-world world
                (sp/value (infer/kernel-infer #(model visited)
                                              (kernel/involutive-kernel 5 spec {:samples :all})
                                              1 {:seed 17 :world-policy :fresh})
                          15000 ::timeout)))]
        (is (not= ::timeout posterior))
        {:draws (mapv (juxt measure/get-value measure/get-trace) (measure/get-contexts posterior))
         :effects @visited :ratios @ratios :native @native})
      (finally
        (sp/release-world! world)
        (is (sp/await-complete world 15000 false))))))

(deftest ordinary-kernel-mixes-detached-and-asynchronous-world-replay
  (let [form '(analysis/model [visited]
                              (let [journal (sp/atom [])
                                    route (sample (dist/flip 0.5) :id :route :init false)
                                    sign (sp/await (sp/task
                                                    (sp/sleep 1)
                                                    (swap! journal conj route)
                                                    (swap! visited conj route)
                                                    (if route 1.0 -1.0)))
                                    events @journal
                                    local (sample (dist/flip 0.5) :id :local :init false)]
                                (observe (dist/normal (if local sign 0.0) 1.0) 0.25 :id :y)
                                [route local events]))
        compiled (compile-model form true)
        detached (mixed-run compiled true)
        forked (mixed-run compiled false)
        ordinary (mixed-run (compile-model form false) false)]
    (is (= 3 (:native detached)))
    (is (= [false true false] (:effects detached)))
    (is (= [[false true [false]] [true true [true]] [true false [true]]
            [true false [true]] [true true [true]]]
           (mapv first (:draws detached))))
    (is (= (dissoc detached :native) (dissoc forked :native) (dissoc ordinary :native)))))

(deftest a-declined-capture-can-regain-its-terminal-plan
  (let [model (compile-model
               '(analysis/model []
                                (let [gate (sample (dist/flip 0.5) :id :gate :init false)
                                      config (sp/await (sp/task (sp/sleep 1) (if gate (list 0.75) [0.25])))
                                      x (sample (dist/flip 0.5) :id :x :init false)]
                                  (observe (dist/normal (first config) 1.0) 0.5 :id :y)
                                  [gate x (first config)]))
               true)
        switch-gate {:propose (constantly {:aux nil :log-q 0.0})
                     :log-q (constantly 0.0)
                     :involution (fn [choices _]
                                   {:choices {:gate (not (:gate choices))} :aux nil :log-jacobian 0.0})}]
    (in-session
     (fn [_ s]
       (let [start (initial s model)
             ordinary (replay start :gate {:gate true} {})
             recovered (with-redefs [involutive/accept? (constantly true)]
                         (:trace (await-op (involutive/step ordinary switch-gate))))
             local (replay recovered :x {:x true} {})]
         (is (region/terminal? start))
         (is (= [true false 0.75] (:trace/result ordinary)))
         (is (region/authorized? ordinary))
         (is (not (region/terminal? ordinary)))
         (is (region/terminal? recovered))
         (is (some? (region/pending-seed local)))
         (is (= [false true 0.25] (:trace/result local))))))))

(deftest opaque-namespace-helper-inside-the-move-uses-ordinary-replay
  (let [model (compile-model
               '(analysis/model [runs]
                                (let [x (sample (dist/flip 0.5) :id :x :init false)
                                      y (sp/await (async-prefix runs))]
                                  (observe (dist/normal y 1.0) (if x 1.0 0.0) :id :y)
                                  x))
               true)
        runs (atom 0)]
    (in-session
     (fn [_ session]
       (let [t (initial session #(model runs))
             candidate (replay t :x {:x true} {})]
         (is (not (region/terminal? t)))
         (is (not (region/terminal? candidate)))
         (is (= 2 @runs))
         (is (= true (:trace/result candidate))))))))

(deftest namespace-models-link-by-the-original-definition
  (let [ns-name (gensym "linked-helper-")
        helper-ns (create-ns ns-name)
        helper (symbol (str ns-name) "reading")
        source `(analysis/model []
                                (let [x# (sample (dist/flip 0.5) :id :x :init false)]
                                  [(sp/await (~helper 2)) x#]))]
    (try
      (binding [*ns* helper-ns]
        (refer 'clojure.core)
        (alias 'laws 'org.replikativ.foerster.dist)
        (compiler/install!)
        (try
          (eval '(def leaf
                   (org.replikativ.foerster.analysis/model []
                                                           (org.replikativ.foerster.effects/observe (laws/normal 0.0 1.0) 0.25 :id :y))))
          (eval '(declare reading))
          (eval '(def reading
                   (org.replikativ.foerster.analysis/model [n]
                                                           (if (zero? n)
                                                             (org.replikativ.spindel.core/await (leaf))
                                                             (org.replikativ.spindel.core/await (reading (dec n)))))))
          (finally (analysis/register-terminal-compiler! nil)))
        ;; The imported form reflects resolution at the definition site.
        (ns-unalias helper-ns 'laws)
        (alias 'laws 'clojure.core))
      (let [v (ns-resolve helper-ns 'reading)
            ordinary (compile-model source false)
            model (compile-model source true)
            pointwise-ordinary (in-session (fn [_ s] (pointwise (initial s ordinary))))]
        (is (some? (analysis/model-definition @v)))
        (is (nil? (analysis/model-definition (with-meta (constantly nil) (meta @v)))))
        (in-session
         (fn [_ s]
           (let [t (initial s model)
                 candidate (replay t :x {:x true} {})]
             (is (region/terminal? t))
             (is (= pointwise-ordinary (pointwise t)))
             (is (= 1 (region/reused-observations candidate)))
             (with-redefs-fn {v (fn [_] (sp/task (observe (dist/normal 2.0 1.0) 3.0 :id :replacement)))}
               (fn []
                 (let [t' (replay t :x {:x true} {})]
                   (is (nil? (region/pending-seed t')))
                   (is (= [3.0 true] (:trace/result t')))
                   (is (= [:x :replacement] (:order (pointwise t'))))
                   (trace/release-against! t' t))))))))
      (finally (remove-ns ns-name)))))

(deftest extended-laws-refresh-observation-entries
  (let [model (compile-model
               '(analysis/model []
                                (let [x (sample (dist/flip 0.5) :id :x :init false)
                                      normal (dist/normal 0.0 1.0)]
                                  (observe (assoc normal :tag x) 0.0 :id :normal)
                                  (observe (assoc (dist/flip 0.5) :tag x) true :id :flip)
                                  (observe (assoc (dist/bernoulli 0.5) :tag x) 1 :id :bernoulli)
                                  (observe (assoc (dist/discrete [1.0 2.0]) :tag x) 0 :id :discrete)
                                  (observe (if x normal (assoc normal :tag false)) 0.0 :id :removed)
                                  (observe (if x (assoc normal :tag true) normal) 0.0 :id :added)
                                  (observe normal 0.0 :id :plain)
                                  x))
               true)]
    (in-session
     (fn [_ session]
       (let [t (initial session model)
             detached (replay t :x {:x true} {})
             ordinary (replay t :x {:x true} {::trace/regions? false})]
         (is (some? (region/pending-seed detached)))
         (is (= (pointwise ordinary) (pointwise detached)))
         (doseq [id [:normal :flip :bernoulli :discrete :removed :added]
                 field [:payload :note]]
           (let [path [:trace/entries id field :dist]]
             (is (= (get-in ordinary path) (get-in detached path)) (str id " " field))))
         (is (identical? (get-in t [:trace/entries :plain])
                         (get-in detached [:trace/entries :plain]))))))))

(deftest changed-observations-preserve-signed-zero
  (let [model (compile-model
               '(analysis/model []
                                (let [x (sample (dist/flip 0.5) :id :x :init false)
                                      y (if x -0.0 0.0)]
                                  (observe (dist/normal y 1.0) y :id :y)))
               true)
        bits (fn [t] (Double/doubleToRawLongBits (get-in t [:trace/entries :y :value])))]
    (in-session
     (fn [_ session]
       (let [t (initial session model)
             detached (replay t :x {:x true} {})
             ordinary (replay t :x {:x true} {::trace/regions? false})]
         (is (some? (region/pending-seed detached)))
         (is (= 0 (bits t)))
         (is (= Long/MIN_VALUE (bits detached) (bits ordinary))))))))

(deftest compiling-choice-options-preserves-their-evaluation-order
  (let [source '(analysis/model []
                                (sample (dist/flip 0.5)
                                        :init (sample (dist/flip 0.5) :id :initial :init true)
                                        :id (if (sample (dist/flip 0.5) :id :address :init true) :x :y)))
        compiled (compile-model source true)
        ordinary (compile-model source false)
        expected (in-session (fn [_ s] (pointwise (initial s ordinary))))]
    (in-session
     (fn [_ s]
       (let [t (initial s compiled)]
         (is (region/terminal? t))
         (is (= [:initial :address :x] (:order expected)))
         (is (= expected (pointwise t))))))))

(def observation-calls-source
  '(analysis/model []
                   (let [open? (sample (dist/flip 0.5) :id :open :init false)
                         shifted? (sample (dist/flip 0.5) :id :shifted :init false)
                         mean (if shifted? 1.0 0.0)]
                     (letfn [(reading [id y] (sp/task (observe (dist/normal mean 1.0) y :id id)))]
                       (when open? (sp/await (reading :left 0.25)))
                       (sp/await (reading :right 0.5))))))

(deftest selective-replay-rebases-retained-observations-and-checks-closure-values
  (let [model (compile-model observation-calls-source true)]
    (in-session
     (fn [_ session]
       (let [initial (initial session model)
             offer region/candidate
             check (fn [state target value reused]
                     (let [candidate (replay state target {target value} {})
                           full (with-redefs [region/candidate (fn [old & args]
                                                                 (apply offer (dissoc old ::region/calls) args))]
                                  (replay state target {target value} {}))
                           detail #(mapv (juxt :address :seq (comp :barrier :note)) (trace/entries %))]
                       (is (some? (region/pending-seed candidate)))
                       (is (= reused (region/reused-observations candidate)))
                       (is (= (pointwise candidate) (pointwise full)))
                       (is (= (detail candidate) (detail full)))
                       candidate))
             born (check initial :open true 1)
             shifted (check initial :shifted true 0)
             removed (check (region/accept! born) :open false 1)]
         (is (= [:open :shifted :left :right] (:order (pointwise born))))
         (is (= 1.0 (get-in shifted [:trace/entries :right :note :dist :mu])))
         (is (= [:open :shifted :right] (:order (pointwise removed))))
         (is (= 1 (count (::region/calls removed))))
         (loop [state (region/accept! removed), i 0]
           (when (< i 80)
             (let [open? (even? i)
                   next (region/accept! (replay state :open {:open open?} {}))]
               (is (= (if open? 2 1) (count (::region/calls next))))
               (recur next (inc i))))))))))

(deftest contextual-and-identity-sensitive-observers-are-not-memoized
  (let [source (fn [data]
                 `(analysis/model []
                                  (let [x# (sample (dist/flip 0.5) :id :x :init false)]
                                    (letfn [(score# [] (sp/task
                                                        (observe (dist/normal 0.0 1.0) ~data :id :reading)))]
                                      (sp/await (score#))
                                      x#))))
        contextual (compile-model (source '(if (isa? ::child ::parent) 2.0 0.0)) true)
        identity-sensitive (compile-model (source '(double (hash (to-array [3])))) true)]
    (in-session
     (fn [_ s]
       (let [old (initial s contextual)]
         (is (region/terminal? old))
         (derive ::child ::parent)
         (try
           (let [fast (replay old :x {:x true} {})
                 full (replay old :x {:x true} {::trace/regions? false})]
             (is (some? (region/pending-seed fast)))
             (is (zero? (region/reused-observations fast)))
             (is (= 2.0 (get-in fast [:trace/entries :reading :value])))
             (is (= (pointwise full) (pointwise fast))))
           (finally (underive ::child ::parent))))))
    (in-session
     (fn [_ s]
       (let [old (initial s identity-sensitive)
             fast (replay old :x {:x true} {})]
         (is (region/terminal? old))
         (is (empty? (::region/calls old)))
         (is (zero? (region/reused-observations fast))))))))

(deftest class-loading-stays-in-the-task
  (let [model (compile-model '(analysis/model []
                                              (let [x (sample (dist/flip 0.5) :id :x :init false)]
                                                (when x (clojure.lang.RT/classForName "java.lang.String"))
                                                x))
                             true)]
    (in-session
     (fn [_ s]
       (let [old (initial s model)
             proposed (replay old :x {:x true} {})]
         (is (not (region/terminal? old)))
         (is (nil? (region/pending-seed proposed)))
         (is (true? (:trace/result proposed))))))))

(deftest a-replaced-score-runs-in-the-world
  (let [model (compile-model observation-calls-source true)
        logpdf dist/logpdf]
    (in-session
     (fn [_ s]
       (let [old (initial s model)]
         (with-redefs [dist/logpdf (fn [law value] (+ (logpdf law value) 2.0))]
           (let [proposed (replay old :open {:open true} {})
                 full (replay old :open {:open true} {::trace/regions? false})]
             (is (nil? (region/pending-seed proposed)))
             (is (= (pointwise full) (pointwise proposed))))))))))

(deftest inconclusive-analysis-and-unsupported-values-use-ordinary-tasks
  (let [source '(analysis/model [id]
                                (let [v (sample (dist/flip 0.4) :id id)]
                                  (observe (dist/normal (if v 1.0 0.0) 1.0) 0.25 :id :y)
                                  v))
        model (compile-model source true)
        ordinary (compile-model source false)]
    (testing "a false ID remains Spindel's implicit occurrence"
      (let [a (in-session (fn [_ s] (pointwise (initial s #(ordinary false)))))]
        (in-session
         (fn [_ s]
           (let [b (initial s #(model false))]
             (is (not (region/terminal? b)))
             (is (every? vector? (keys (trace/choices b))))
             (is (= a (pointwise b))))))))
    (testing "the driver's returned task owns its completion"
      (in-session
       (fn [_ s]
         (let [t (initial s #(sp/task (sp/await (model :x)) :parent))]
           (is (= :parent (:trace/result t)))
           (is (not (region/terminal? t))))))))
  (testing "redefined host calls are evaluated by the ordinary continuation"
    (let [model (compile-model branch-source true)
          original range]
      (in-session
       (fn [_ s]
         (with-redefs [clojure.core/range (fn [& args] (apply original args))]
           (let [t (initial s model)]
             (is (= [false 0.0] (:trace/result t)))
             (is (not (region/terminal? t))))))))))

(deftest user-draw-density-uses-ordinary-execution
  (let [model (compile-model '(analysis/model [] (sample (dist/normal 0.0 1.0) :id :x)) true)
        law-type (class (dist/normal 0.0 1.0))
        previous (get-in dist/DrawDensity [:impls law-type])
        calls (atom 0)]
    (try
      (extend law-type dist/DrawDensity
              {:-draw-logpdf (fn [law value]
                               (swap! calls inc)
                               (dist/logpdf law value))})
      (in-session
       (fn [_ s]
         (let [t (initial s model)]
           (is (not (region/terminal? t)))
           (is (number? (:trace/result t)))
           (is (= 1 @calls)))))
      (finally (extend law-type dist/DrawDensity previous)))))

(deftest region-entry-can-arrive-before-the-model-factory-returns
  (let [model (compile-model branch-source true)
        entry (promise)
        original region/entry-decision]
    (with-redefs [region/entry-decision (fn [& args] (deliver entry true) (apply original args))]
      (in-session
       (fn [_ s]
         (let [t (initial s #(let [root (model)]
                               (assert (= true (deref entry 5000 :timeout)))
                               root))]
           (is (region/terminal? t))))))))

(deftest smc-uses-the-same-observation-frontiers
  (let [run (fn [model]
              (let [w (sp/world)]
                (try
                  (let [out (sp/with-world w (await-op (smc/smc model 8 {:seed [19 11]})))]
                    {:count (count (:history out))
                     :log-z (measure/log-marginal out)
                     :draws (mapv (fn [[p weight]] [(measure/get-value p) weight])
                                  (measure/get-particles out))})
                  (finally (sp/release-world! w)
                           (is (sp/await-complete w 15000 false))))))
        a (run (compile-model branch-source false))
        b (run (compile-model branch-source true))]
    (is (= 4 (:count a)))
    (is (= a b))))

(defn- walk-run [model args k]
  (let [w (sp/world)
        factory (atom 0)
        hits (atom 0)
        fixed (atom 0)
        reused (atom 0)
        candidate region/candidate
        ratio region/walk-ratio]
    (try
      (sp/with-world w
        (with-redefs [region/candidate (fn [& args]
                                         (when-let [t (apply candidate args)]
                                           (swap! hits inc)
                                           (swap! reused + (region/reused-observations t))
                                           t))
                      region/walk-ratio (fn [old next target]
                                          (when-let [r (ratio old next target)]
                                            (let [expected (trace/mh-log-ratio old next (constantly 0.0) target
                                                                               (trace/tempered-score 1.0))]
                                              (when-not (= r expected)
                                                (throw (ex-info "Wrong local MH ratio" {:expected expected :actual r}))))
                                            (swap! fixed inc)
                                            r))]
          (let [result (sp/value (infer/kernel-infer #(do (swap! factory inc) (apply model args))
                                                     k
                                                     1 {:seed 17 :world-policy :fresh})
                                 30000 ::timeout)]
            (is (= 1 @factory))
            (is (not= ::timeout result))
            {:hits @hits :fixed @fixed :reused @reused
             :draws (mapv (juxt measure/get-value measure/get-trace) (measure/get-contexts result))})))
      (finally
        (sp/release-world! w)
        (is (sp/await-complete w 15000 false))))))

(defn- compare-walk [form args n]
  (let [k (kernel/random-walk-mh-kernel n {:step-size 0.5 :samples :all})
        ordinary (walk-run (compile-model form false) args k)
        scored (walk-run (compile-model form true) args k)]
    (is (zero? (:hits ordinary)))
    (is (= n (count (:draws scored))))
    (is (= (:draws ordinary) (:draws scored)))
    (dissoc scored :draws)))

(deftest automatic-walk-retains-the-full-measure
  (let [form '(analysis/model [xs ns ys]
                              (let [a (sample (dist/normal 0.0 1.0) :id :a :init 0.0)
                                    b (sample (dist/normal a 1.0) :id :b)]
                                (loop [i 0]
                                  (when (< i (count xs))
                                    (observe (dist/binomial (nth ns i) (/ 1.0 (+ 1.0 (Math/exp (- (+ a (* b (nth xs i))))))))
                                             (nth ys i) :id [:putt i])
                                    (recur (inc i))))
                                {:a a :b b}))]
    (is (= {:hits 64 :fixed 64 :reused 0}
           (compare-walk form [[1.0 2.0 3.0] [4 7 11] [2 3 4]] 64)))))

(deftest walk-recomputes-the-changing-branch
  (let [scan @#'trace/detached-ratio
        changes (atom #{})
        guards (atom nil)]
    (with-redefs [trace/detached-ratio
                  (fn [old next selection]
                    (when-some [actual (scan old next selection)]
                      (let [from (::trace/restart next)
                            expected (trace/mh-log-ratio old next selection from (trace/tempered-score 1.0))]
                        (when-not (= (Double/doubleToRawLongBits expected) (Double/doubleToRawLongBits actual))
                          (throw (ex-info "Wrong detached MH ratio" {:expected expected :actual actual})))
                        (when-not @guards
                          (let [redraw (assoc-in next [:trace/entries :split :note :redrawn?] true)]
                            (reset! guards [(region/suffix-start old next ::wrong-entrance)
                                            (region/suffix-start old old from)
                                            (scan old redraw selection)])))
                        (swap! changes conj (compare (count (:trace/order next)) (count (:trace/order old))))
                        actual)))]
      (let [{:keys [hits fixed]} (compare-walk branch-source [] 80)]
        (is (= 80 hits))
        (is (< fixed hits))
        (is (= [nil nil nil] @guards))
        (is (every? @changes [-1 1]))))))

(deftest walk-reuses-only-independent-observations
  (let [form '(analysis/model []
                              (letfn [(score [x id]
                                        (sp/task (observe (dist/normal x 1.0) 1.0 :id id)))]
                                (let [x (sample (dist/normal 0.0 1.0) :id :x)
                                      y (sample (dist/normal 0.0 1.0) :id :y)]
                                  (sp/await (score x :a))
                                  (sp/await (score y :b))
                                  [x y])))]
    (is (= {:hits 40 :fixed 40 :reused 40} (compare-walk form [] 40)))))

(deftest walk-after-an-async-prefix
  (let [form '(analysis/model []
                              (let [offset (sp/await (sp/task 3.0))
                                    x (sample (dist/normal offset 1.0) :id :x)]
                                (observe (dist/normal x 1.0) 1.0 :id :y)
                                x))]
    (is (= 32 (:fixed (compare-walk form [] 32))))))

(deftest walk-can-alternate-world-and-local-proposals
  (let [form '(analysis/model []
                              (let [route (sample (dist/flip 0.5) :id :route)
                                    offset (sp/await (sp/task (sp/sleep 1) (if route 3.0 2.0)))
                                    x (sample (dist/normal offset 1.0) :id :x)]
                                (observe (dist/normal x 1.0) 1.0 :id :y)
                                [x route]))
        {:keys [fixed hits]} (compare-walk form [] 60)]
    (is (< 0 fixed 60))
    (is (= hits fixed))))

(deftest composed-walks-preserve-selection-and-iteration-streams
  (let [form '(analysis/model []
                              (let [x (sample (dist/normal 0.0 1.0) :id :x)]
                                (observe (dist/normal x 1.0) 1.0 :id :y)
                                x))
        model (compile-model form true)
        ordinary (compile-model form false)
        a (kernel/random-walk-mh-kernel 1 {:step-size 0.1})
        b (kernel/random-walk-mh-kernel 1 {:step-size 0.9})
        mix (kernel/mixture 1 [[1 a] [2 b]])]
    (doseq [[k expected] [[(kernel/cycle 30 [mix a] {:samples :all}) 60]
                          [(kernel/cycle 30 [a (kernel/single-site-mh-kernel 1)] {:samples :all}) 0]]]
      (let [r (walk-run model [] k)]
        (is (= expected (:hits r)))
        (is (= (:draws r) (:draws (walk-run ordinary [] k))))))))

(deftest a-custom-kernels-name-does-not-authorize-detached-execution
  (let [model (compile-model '(analysis/model []
                                              (sample (dist/normal 0.0 1.0) :id :x)) true)
        visited (atom [])
        custom (fn [id]
                 (kernel/kernel 1 (fn [t _]
                                    (swap! visited conj [(region/terminal? t)
                                                         (some? (get-in t [:trace/entries :x :savepoint]))])
                                    (fn [resolve _] (resolve {:trace t :accepted? false})))
                                {:id id :samples :all}))]
    (doseq [k [(custom :random-walk-mh)
               (custom :involutive)
               (kernel/cycle 1 [(kernel/random-walk-mh-kernel 1)
                                (custom :random-walk-mh)] {:samples :all})]]
      (walk-run model [] k))
    (is (= (repeat 3 [false true]) @visited))))

(deftest open-printers-never-run-speculatively
  (let [calls (atom 0)]
    (defmethod print-method ::custom [value writer]
      (.write ^java.io.Writer writer (str (swap! calls inc))))
    (try
      (let [model (compile-model
                   '(analysis/model []
                                    (let [p (pr-str (with-meta [1 2] {:type ::custom}))
                                          x (sample (dist/flip 0.5) :id :x)]
                                      [p {:x x}])) true)]
        (in-session
         (fn [_ s]
           (let [t (initial s model)]
             (is (= "1" (first (:trace/result t))))
             (is (= 1 @calls))))))
      (finally (remove-method print-method ::custom)))))

(deftest dynamic-reads-stay-in-the-model-task
  (let [model (compile-model
               '(analysis/model []
                                (let [x (sample (dist/flip 0.5) :id :x)]
                                  [x *print-readably*])) true)]
    (in-session
     (fn [_ s]
       (let [t (initial s #(binding [*print-readably* false] (model)))]
         (is (false? (second (:trace/result t))))
         (is (not (region/terminal? t))))))))

(deftest string-conversion-respects-task-bindings
  (doseq [conversion ['(str [x 2]) '(String/valueOf [x 2])]]
    (let [model (compile-model
                 (list 'analysis/model []
                       (list 'let '[x (sample (dist/flip 0.5) :id :x :init false)] conversion)) true)]
      (in-session
       (fn [_ s]
         (let [t (initial s #(binding [*print-length* 1] (model)))
               candidate (replay t :x {:x true} {})
               ordinary (replay t :x {:x true} {::trace/regions? false})]
           (is (= "[false ...]" (:trace/result t)))
           (is (= "[true ...]" (:trace/result ordinary)))
           (is (= (:trace/result ordinary) (:trace/result candidate)))))))))
