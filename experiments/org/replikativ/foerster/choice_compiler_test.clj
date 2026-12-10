(ns org.replikativ.foerster.choice-compiler-test
  (:require [clojure.test :refer [deftest is]]
            [org.replikativ.foerster.choice-compiler :as compiler]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.effects :as effects :refer [sample]]
            [org.replikativ.foerster.runtime.async :as async]
            [org.replikativ.foerster.runtime.trace :as trace]
            [org.replikativ.foerster.tracked :as tracked]
            [org.replikativ.spindel.core :as sp]
            [org.replikativ.spindel.savepoint :as savepoint]))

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
    (compiler/install! (if prepared? effects/prepare-choice (constantly nil)))
    (try
      (eval form)
      (finally (compiler/install! (constantly nil))))))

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
