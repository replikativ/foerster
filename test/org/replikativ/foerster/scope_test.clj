(ns org.replikativ.foerster.scope-test
  (:require [org.replikativ.foerster.runtime.async :as async]
            [clojure.test :refer [deftest is]]
            [is.simm.partial-cps.async :as pcps]
            [org.replikativ.foerster.runtime.scope :as scope]
            [org.replikativ.spindel.core :as spindel :refer [task]])
  (:import [java.util.concurrent CompletableFuture]))

(defn- completion [operation]
  (let [p (promise)]
    ((async/op-of operation) #(deliver p [:ok %]) #(deliver p [:error %]))
    p))

(deftest close-waits-for-an-acquisition-already-in-flight
  (let [s (scope/create) entered (promise) proceed (promise) released (atom [])
        acquisition (future (scope/acquire! s #(do (deliver entered true) @proceed :resource)
                                            (fn [r] (fn [resolve _] (swap! released conj r) (resolve nil)))))]
    (is (= true (deref entered 5000 ::timeout)))
    (let [closed (completion (scope/close! s))]
      (is (= ::waiting (deref closed 10 ::waiting)))
      (is (thrown? clojure.lang.ExceptionInfo (scope/acquire! s (constantly :late) identity)))
      (deliver proceed true)
      (is (= :resource (deref acquisition 5000 ::timeout)))
      (is (= [:ok nil] (deref closed 5000 ::timeout)))
      (is (= [:resource] @released))
      (is (= [:ok nil] @(completion (scope/close! s)))))))

(deftest all-resources-are-released-after-a-cleanup-failure
  (let [s (scope/create) released (atom []) bad (ex-info "bad release" {})]
    (doseq [r [:first :second :third]]
      (scope/acquire! s (constantly r)
                      (fn [x] (fn [resolve reject]
                                (swap! released conj x)
                                (if (= x :second) (reject bad) (resolve nil))))))
    (let [[tag error] @(completion (scope/close! s))]
      (is (= :error tag))
      (is (= [:third :second :first] @released))
      (is (= [bad] (:errors (ex-data error))))
      (is (identical? error (second @(completion (scope/close! s))))))))

(deftest inference-failure-remains-the-cause-if-cleanup-fails
  (binding [spindel/*world* (spindel/world)]
    (let [original (ex-info "model failure" {}) cleanup (ex-info "cleanup failure" {})
          [_ error] @(completion
                      (scope/run (fn [s]
                                   (scope/acquire! s (constantly :resource)
                                                   (fn [_] (fn [_ reject] (reject cleanup))))
                                   (task (throw original)))))]
      (is (identical? original (ex-cause error)))
      (is (= ::scope/cleanup-failed (:type (ex-data error)))))))

(deftest cancellation-awaits-asynchronous-resource-finalization
  (let [root (spindel/world)
        child (spindel/fork! root)
        resources (scope/create)
        close (scope/close! resources)
        proceed (CompletableFuture.)
        cleanup (promise)
        releasing (promise)
        entered (promise)
        finalized (promise)]
    (try
      (binding [spindel/*world* child]
        (task
         (spindel/await-op
          (fn [resolve reject]
            (scope/acquire! resources (constantly :resource)
                            (fn [_]
                              (fn [released _]
                                (deliver releasing true)
                                (.thenRunAsync proceed #(binding [pcps/*in-trampoline* false]
                                                          (released nil))))))
            (spindel/on-cancel! #(close resolve reject))
            ;; The child owns the native operation for as long as its scope
            ;; has a resource to release. Its parent can join that close.
            (deliver cleanup
                     (spindel/cleanup-operation
                      root
                      (fn [ok fail]
                        (close (fn [v] (resolve v) (ok v))
                               (fn [e] (reject e) (fail e)))
                        nil)))))))
      (let [operation (deref cleanup 5000 nil)]
        (when (is (some? operation))
          (binding [spindel/*world* root]
            (let [t (task (try
                            (deliver entered true)
                            (spindel/await (spindel/deferred))
                            (finally
                              (spindel/await-finalization operation)
                              (deliver finalized true))))
                  joined (promise)]
              (spindel/on-joined t #(deliver joined (realized? finalized)))
              (is (true? (deref entered 5000 false)))
              (spindel/cancel-task! t)
              (is (true? (deref releasing 5000 false)))
              ;; T14 publishes cancellation before T26 permits retirement.
              (is (= :cancelled (try (spindel/value t 5000 ::timeout)
                                     (catch clojure.lang.ExceptionInfo e
                                       (if (spindel/cancelled? e) :cancelled (throw e))))))
              (is (not (realized? joined)))
              (.complete proceed nil)
              (is (true? (deref joined 5000 false)))))))
      (finally
        (.complete proceed nil)
        (spindel/release-world! root)
        (is (true? (spindel/await-complete root 5000 false)))))))

(deftest thousands-of-synchronous-releases-are-stack-safe-and-exactly-once
  (let [s (scope/create) released (atom [])]
    (dotimes [i 10000]
      (scope/acquire! s (constantly i)
                      (fn [x] (fn [resolve _] (swap! released conj x) (resolve nil)))))
    (is (= [:ok nil] (deref (completion (scope/close! s)) 10000 ::timeout)))
    (is (= (vec (reverse (range 10000))) @released))))
