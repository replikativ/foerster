(ns org.replikativ.foerster.scope-test
  (:require [org.replikativ.foerster.runtime.async :as async]
            [clojure.test :refer [deftest is]]
            [org.replikativ.foerster.runtime.scope :as scope]
            [org.replikativ.spindel.core :as spindel :refer [task]]))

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
  (spindel/with-world (spindel/world)
    (let [original (ex-info "model failure" {}) cleanup (ex-info "cleanup failure" {})
          [_ error] @(completion
                      (scope/run (fn [s]
                                   (scope/acquire! s (constantly :resource)
                                                   (fn [_] (fn [_ reject] (reject cleanup))))
                                   (task (throw original)))))]
      (is (identical? original (ex-cause error)))
      (is (= ::scope/cleanup-failed (:type (ex-data error)))))))

(deftest thousands-of-synchronous-releases-are-stack-safe-and-exactly-once
  (let [s (scope/create) released (atom [])]
    (dotimes [i 10000]
      (scope/acquire! s (constantly i)
                      (fn [x] (fn [resolve _] (swap! released conj x) (resolve nil)))))
    (is (= [:ok nil] (deref (completion (scope/close! s)) 10000 ::timeout)))
    (is (= (vec (reverse (range 10000))) @released))))
