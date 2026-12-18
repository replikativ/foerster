(ns org.replikativ.foerster.choice-compiler-test
  (:require [clojure.test :refer [deftest is]]
            [org.replikativ.spindel.compiler :as compiler]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.effects :as effects :refer [sample]]
            [org.replikativ.foerster.inference.smc :as smc]
            [org.replikativ.foerster.measure :as measure]
            [org.replikativ.foerster.runtime.async :as async]
            [org.replikativ.foerster.runtime.trace :as trace]
            [org.replikativ.foerster.tracked :as tracked]
            [org.replikativ.spindel.core :as sp]
            [org.replikativ.spindel.savepoint :as savepoint]
            [org.replikativ.spindel.trace :as sp-trace]))

(defmacro sample-via-macro [distribution & options]
  (with-meta `(sample ~distribution ~@options) (meta &form)))

(defn- await-op [operation]
  (let [done (promise)]
    ((async/op-of operation) #(deliver done [:ok %]) #(deliver done [:error %]))
    (let [[status value] (deref done 15000 [:timeout nil])]
      (case status
        :ok value
        :error (throw value)
        :timeout (throw (ex-info "Trace operation timed out" {}))))))

(defn- compile-model [form prepared?]
  (binding [*ns* (the-ns 'org.replikativ.foerster.choice-compiler-test)]
    (if prepared?
      (eval form)
      (with-redefs [compiler/prepare-effect (constantly nil)]
        (eval form)))))

(defn- run [factory options]
  (let [root (sp/world)
        session (savepoint/open! root {:seed [13 37]})]
    (try
      (let [t (await-op (trace/run session factory (trace/policy {:init? true})
                                   (assoc options :anchor? trace/anchor?)))]
        {:result (:trace/result t)
         :error (some-> (:trace/error t) ex-data)
         :pending (get-in t [:trace/pending :savepoint/address])
         :weight (trace/log-weight t)
         :anchors (into #{} (comp (filter :savepoint) (map :address)) (trace/entries t))
         :entries (mapv #(dissoc % :savepoint ::tracked/run) (trace/entries t))})
      (finally
        (await-op (savepoint/close-op session))
        (sp/release-world! root)
        (is (sp/await-complete root 15000 false))))))

(deftest preparation-preserves-addresses-arguments-and-frontiers
  (let [body '(fn [calls]
                (sp/task
                 (sp/with-path [:section]
                   (let [auto (sample (do (swap! calls conj :law) (dist/flip 0.5))
                                      :id (do (swap! calls conj :id) false)
                                      :init (do (swap! calls conj :init) true))
                         renamed (sample-via-macro (dist/flip 1.0) :id :discarded :id :explicit)
                         dynamic (sample (dist/flip 1.0) (do (swap! calls conj :key) :id) :dynamic)
                         shadow (let [sample vector] (sample :shadowed))]
                     (infer/observe (dist/flip 0.8) auto :id :report)
                     [auto renamed dynamic shadow]))))
        option-parser (ns-resolve 'org.replikativ.foerster.effects 'site-options!)
        parse @option-parser
        trial (fn [prepared? options]
                (let [model (compile-model body prepared?)
                      calls (atom [])
                      parses (atom 0)
                      t (with-redefs-fn {option-parser (fn [args]
                                                         (swap! parses inc)
                                                         (parse args))}
                          #(run (fn [] (model calls)) options))]
                  [t @calls @parses]))
        [ordinary calls parses] (trial false {})
        [prepared prepared-calls prepared-parses] (trial true {})
        stop {:until #(= [:section :report] (:savepoint/address %))}
        [frontier] (trial true stop)]
    (is (= ordinary prepared))
    (is (= [true true true [:shadowed]] (:result prepared)))
    (is (= [:law :id :init :key] calls prepared-calls))
    (is (= 4 parses))
    (is (= 1 prepared-parses) "Only the dynamically computed key needs the runtime parser")
    (is (= [[:section :explicit] [:section :dynamic] [:section :report]]
           (mapv :address (rest (:entries prepared)))))
    (let [[path occurrence] (get-in prepared [:entries 0 :address])]
      (is (= :section path))
      (is (and (vector? occurrence) (= 2 (count occurrence))) "A false ID uses the ordinary frame and occurrence"))
    (is (= [:section :report] (:pending frontier)))
    (is (= (first (trial false stop)) frontier))))

(deftest preparation-preserves-errors-and-in-world-recording
  (let [body '(fn []
                (tracked/tracked-model []
                                       (let [x (sample (dist/flip 1.0) :id :x)]
                                         (infer/observe (dist/flip 0.7) x :id :y)
                                         x)))
        invalid '(fn [] (sp/task (sample (dist/flip 1.0) :unknown true)))
        prepared (run (compile-model body true) {})
        error (run (compile-model invalid true) {})]
    (is (= prepared (run (compile-model body false) {})))
    (is (= true (:result prepared)))
    (is (= [:x :y] (mapv :address (:entries prepared))))
    (is (empty? (:anchors prepared)))
    (is (= ::effects/invalid-site-options (get-in error [:error :type])))
    (is (= error (run (compile-model invalid false) {})))))

(deftest unhandled-prepared-observation-scores-once-and-returns-its-value
  (let [form '(fn [] (sp/task (infer/observe (dist/flip 0.75) false :id :y)))]
    (doseq [prepared? [false true]]
      (let [model (compile-model form prepared?)
            w (sp/world)]
        (try
          (is (false? (sp/with-world w (sp/value (model) 5000 ::timeout))))
          (is (= (dist/logpdf (dist/flip 0.75) false)
                 (sp/get-in-world w [:inference :log-weight])))
          (finally
            (sp/release-world! w)
            (is (sp/await-complete w 5000 false))))))))

(deftest prepared-observations-follow-the-current-inference-policy
  (let [body '(fn []
                (sp/task
                 (let [x (sample (dist/flip 0.4) :id :x :init false)
                       center (if x 1.0 0.0)]
                   (if x
                     (infer/observe (dist/normal center 1.0) 0.5 :id :before)
                     (infer/observe (dist/normal 0.0 1.0) 0.5 :id :before))
                   (let [v (sp/await (sp/task 0.25))]
                     (infer/observe (dist/flip 0.7) x :id :boolean)
                     (infer/observe (dist/normal center 1.0) v :id :after)
                     x))))
        ordinary (compile-model body false)
        prepared (compile-model body true)
        inlined (atom [])
        dispatch sp-trace/prepared-op
        capture (fn [w site payload address]
                  (let [op (dispatch w site payload address)]
                    (when (= :value (first op)) (swap! inlined conj address))
                    op))
        replay (fn [model {:keys [wrap move-options] :or {wrap identity} :as opts}]
                 (let [root (sp/world)
                       session (savepoint/open! root {:seed [13 37]})]
                   (try
                     (let [initial (await-op (trace/run session model (trace/policy {:init? true})
                                                        {:anchor? trace/anchor?}))
                           move (wrap (trace/policy (merge {:keep? true :constraints {:x true}} move-options)))
                           candidate (await-op (trace/reexecute initial #{:x} move
                                                                (assoc (dissoc opts :wrap :move-options) ::trace/inline-observations? true)))]
                       {:result (:trace/result candidate)
                        :weight (trace/log-weight candidate)
                        :pending (get-in candidate [:trace/pending :savepoint/address])
                        :restart (::trace/restart candidate)
                        :entries (mapv #(dissoc % :savepoint) (trace/entries candidate))})
                     (finally
                       (await-op (savepoint/close-op session))
                       (sp/release-world! root)
                       (is (sp/await-complete root 15000 false))))))
        particle-run (fn [model]
                       (let [root (sp/world)]
                         (try
                           (let [m (sp/with-world root
                                     (await-op (smc/smc model 8 {:seed [13 37]})))]
                             {:barriers (count (:history m))
                              :evidence (measure/log-marginal m)
                              :particles (mapv (fn [[p weight]] [(measure/get-value p) weight])
                                               (measure/get-particles m))})
                           (finally
                             (sp/release-world! root)
                             (is (sp/await-complete root 15000 false))))))]
    (with-redefs [sp-trace/prepared-op capture]
      (let [baseline (replay ordinary {})]
        (is (true? (:result baseline)))
        (is (= :x (:restart baseline)))
        (is (= baseline (replay prepared {})))
        (is (= [:before :after] @inlined)))
      (reset! inlined [])
      (is (= (replay ordinary {}) (replay prepared {::trace/replay? true})))
      (is (empty? @inlined))
      (let [calls (atom [])
            opts {:wrap (fn [policy]
                          (with-meta (fn [sp old]
                                       (swap! calls conj (:savepoint/address sp))
                                       (policy sp old))
                            (meta policy)))}
            baseline (replay ordinary opts)
            expected @calls]
        (is (some #{:before} expected))
        (reset! calls [])
        (is (= baseline (replay prepared opts)))
        (is (= expected @calls))
        (is (empty? @inlined)))
      (reset! inlined [])
      (doseq [opts [{:anchor? (fn [sp] (trace/anchor? sp))}
                    {:move-options {:interventions {:before {:do 2.0}}}}
                    {:move-options {:simulate-observed? true}}]]
        (is (= (replay ordinary opts) (replay prepared opts)))
        (is (empty? @inlined)))
      (let [original dist/logpdf]
        (with-redefs [dist/logpdf (fn [law value] (+ 1.0 (original law value)))]
          (is (= (replay ordinary {}) (replay prepared {})))
          (is (empty? @inlined))))
      (let [opts {:until #(= :before (:savepoint/address %))}
            parked (replay prepared opts)]
        (is (= :before (:pending parked)))
        (is (= (replay ordinary opts) parked))
        (is (empty? @inlined)))
      (let [baseline (particle-run ordinary)]
        (is (= 3 (:barriers baseline)))
        (is (= baseline (particle-run prepared)))
        (is (empty? @inlined))))))

(deftest prepared-loop-checks-each-observation-once-across-publication
  (let [body '(fn [prefix calls]
                (sp/task
                 (let [scale (sp/await (sp/task (swap! prefix inc)
                                                (double (reduce + (range 50000)))))
                       x (sample (dist/flip 0.4) :id :x :init false)
                       apply-score (dist/normal (if x 1.0 0.0) 1.0)]
                   (sp/with-path [:score]
                     (loop [i 0]
                       (if (< i 5)
                         (do (infer/observe (if (= i 2) (dist/flip 0.7) apply-score)
                                            (do (swap! calls conj i)
                                                (if (= i 2) x (/ (double i) scale)))
                                            :id false)
                             (recur (inc i)))
                         x))))))
        decisions (atom [])
        decide @#'trace/inline-observation
        trial (fn [strategy stop?]
                (let [model (compile-model body strategy)
                      root (sp/world)
                      session (savepoint/open! root {:seed [13 37]})
                      prefix (atom 0)
                      calls (atom [])]
                  (try
                    (let [initial (await-op (trace/run session #(model prefix calls)
                                                       (trace/policy {:init? true})
                                                       {:anchor? trace/anchor?}))
                          _ (reset! calls [])
                          report (trace/policy {:keep? true :constraints {:x true}})
                          opts (cond-> {::trace/inline-observations? true}
                                 stop? (assoc :until (fn [_] (= 1 (count @calls)))))
                          result (await-op (trace/reexecute initial #{:x} report opts))]
                      {:prefix @prefix
                       :calls @calls :result (:trace/result result)
                       :pending (boolean (:trace/pending result))
                       :error (:trace/error result) :weight (trace/log-weight result)
                       :entries (mapv #(dissoc % :savepoint) (trace/entries result))})
                    (finally
                      (await-op (savepoint/close-op session))
                      (sp/release-world! root)
                      (is (sp/await-complete root 15000 false))))))]
    (with-redefs [trace/inline-observation
                  (fn [& args]
                    (let [result (apply decide args)]
                      (swap! decisions conj (boolean result))
                      result))]
      (let [ordinary (trial false false)]
        (is (nil? (:error ordinary)))
        (is (= 1 (:prefix ordinary)))
        (is (= [0 1 2 3 4] (:calls ordinary)))
        (is (= ordinary (trial true false)))
        (is (= [true true false true true] @decisions)))
      (reset! decisions [])
      (let [frontier (trial false true)]
        (is (:pending frontier))
        (is (= [0] (:calls frontier)))
        (is (= frontier (trial true true)))
        (is (empty? @decisions))))))
