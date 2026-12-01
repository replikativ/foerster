(ns org.replikativ.foerster.inference-failure-test
  "Regression test: a particle's spin failure must resolve the inference
  (re-throwing the failure to the caller) — NOT hang forever waiting for the
  other particles. Observed in production (on the retired coordinator) as
  14k leaked threads and parked dispatch threads."
  (:refer-clojure :exclude [await])
  (:require [clojure.test :refer [deftest is testing use-fixtures]]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.runtime.lifetime :as lifetime]
            [org.replikativ.spindel.core :as spindel :refer [task]]
            [org.replikativ.foerster.runtime.async :refer [await-op]]
            [org.replikativ.spindel.savepoint :as sp]))

(defn clean-context-fixture [f]
  (binding [spindel/*world* nil]
    (f)))

(use-fixtures :each clean-context-fixture)

(deftest test-particle-failure-resolves-not-hangs
  (testing "When every particle's spin throws, smc-infer must propagate
            the failure to the caller within a bounded time — not hang
            forever waiting for completion notifications that will
            never arrive."
    (let [context (spindel/world)]
      (try
        (binding [spindel/*world* context]
          (let [;; A model whose spin body throws — every particle fails
            ;; identically. This mirrors the production failure mode
            ;; (a broken model where `sample` runs outside spin context
            ;; and throws on every particle).
                failing-model (fn [] (task
                                      (throw (ex-info "model went boom"
                                                      {:reason :regression-test}))))

                outer (task
                       (try
                         (let [m (await-op (infer/smc-infer failing-model 3))]
                        ;; Should never reach here — the inference must
                        ;; throw the InferenceFailure rather than return
                        ;; a measure when every particle errored.
                           {:status :unexpected-success :measure m})
                         (catch Throwable t
                           {:status :threw
                            :message (ex-message t)
                            :cause-message (some-> t ex-cause ex-message)})))

        ;; Bounded wall-clock: a regression that re-introduces the hang
        ;; would block on the inference forever. 5s is generous — the
        ;; expected path is "fail fast, the moment any particle throws"
        ;; (well under 1s with 3 particles).
                result (spindel/value outer 5000 ::timed-out)]
            (is (not= ::timed-out result)
                "smc-infer must NOT hang when particles fail")
            (when (not= ::timed-out result)
              (is (= :threw (:status result))
                  (str "outer spin must propagate the inference failure, got: "
                       (pr-str result)))
              (is (re-find #"Inference failed" (str (:message result)))
                  "thrown error message identifies it as an inference failure")
              (is (re-find #"boom" (str (:cause-message result)))
                  "the original model error is preserved as the cause"))))
        (finally (spindel/release-world! context))))))

(deftest terminal-particle-does-not-release-worlds-during-launch
  (let [caller (spindel/world)
        error (ex-info "first particle failed" {})
        handled (promise)
        launch (promise)
        closed? (atom false)
        install! sp/install-handlers!
        resume! sp/resume
        close! sp/close!]
    (try
      (with-redefs [sp/install-handlers!
                    (fn [world handlers]
                      (install! world
                                (if-let [on-error (get handlers sp/error-site)]
                                  (assoc handlers sp/error-site
                                         (fn [event]
                                           (on-error event)
                                           (when (identical? error (:savepoint/payload event))
                                             (deliver handled true))))
                                  handlers)))
                    sp/resume
                    (fn [savepoint value]
                      (let [first-particle? (and (= :first-choice (:savepoint/address savepoint))
                                                 (zero? (spindel/get-in-world (:savepoint/world savepoint)
                                                                              [:inference :slot])))]
                        (resume! savepoint value)
                        (when first-particle?
                          (deliver launch [(deref handled 5000 ::timed-out) @closed?]))))
                    sp/close!
                    (fn [session]
                      (fn [resolve reject]
                        (reset! closed? true)
                        ((close! session) resolve reject)))]
        (let [t (binding [spindel/*world* caller]
                  (infer/smc-infer
                   (fn [] (task (infer/sample (dist/flip 0.5) :id :first-choice)
                                (throw error)))
                   2 {:seed 17}))
              result (try (spindel/value t 5000 ::timed-out)
                          (catch Exception e e))]
          (is (identical? error (ex-cause result)))
          (is (= [true false] (deref launch 5000 ::timed-out))
              "the first particle's error is handled while the launch still owns its worlds")
          (is @closed?)))
      (finally
        (spindel/release-world! caller)
        (is (true? (spindel/await-complete caller 5000 ::timed-out)))))))

(deftest cancellation-waits-for-admitted-particle-setup-before-releasing-worlds
  (let [caller (spindel/world)
        admitted (promise)
        cancelled (promise)
        updated (promise)
        release-requested? (atom false)
        update! spindel/update-in-world!
        release! spindel/release-world!
        cancel! lifetime/cancel!]
    (try
      (with-redefs [lifetime/cancel!
                    (fn [l]
                      (cancel! l)
                      (deliver cancelled @release-requested?))
                    spindel/release-world!
                    (fn [world]
                      (reset! release-requested? true)
                      (release! world))
                    spindel/update-in-world!
                    (fn [world path f & args]
                      (if (and (= [:inference :slot] path) (deliver admitted world))
                        (do
                          (deref cancelled 5000 ::timed-out)
                          (try
                            (let [result (apply update! world path f args)]
                              (deliver updated :updated)
                              result)
                            (catch Exception e
                              (deliver updated e)
                              (throw e))))
                        (apply update! world path f args)))]
        (let [t (binding [spindel/*world* caller]
                  (infer/smc-infer
                   (fn [] (task (infer/sample (dist/flip 0.5) :id :first-choice)
                                (spindel/await (spindel/deferred))))
                   2 {:seed 17}))
              particle (deref admitted 5000 ::timed-out)]
          (is (spindel/world? particle))
          (spindel/cancel-task! t)
          (is (false? (deref cancelled 5000 ::timed-out))
              "cancellation defers requesting world release until admitted setup returns")
          (is (= :updated (deref updated 5000 ::timed-out)))
          (when (spindel/world? particle)
            (is (true? (spindel/await-complete particle 5000 ::timed-out))))))
      (finally
        (spindel/release-world! caller)
        (is (true? (spindel/await-complete caller 5000 ::timed-out)))))))
