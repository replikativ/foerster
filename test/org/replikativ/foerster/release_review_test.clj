(ns org.replikativ.foerster.release-review-test
  (:require [clojure.test :refer [deftest is testing]]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.inference.cascade :as cascade]
            [org.replikativ.foerster.inference.enumerate :as enumerate]
            [org.replikativ.foerster.inference.smc :as smc]
            [org.replikativ.foerster.moves.kernel :as k]
            [org.replikativ.foerster.runtime.gfi :as gfi]
            [org.replikativ.foerster.runtime.trace :as trace]
            [org.replikativ.foerster.tracked :refer [tracked-model]]
            [org.replikativ.spindel.core :as sp :refer [task]]
            [org.replikativ.spindel.savepoint :as savepoint]))

(defn- outcome [operation]
  (let [p (promise)]
    (try (operation #(deliver p [:ok %]) #(deliver p [:error %]))
         (catch Throwable e (deliver p [:error e])))
    (deref p 10000 [:timeout nil])))

(defn- value! [operation]
  (let [[status value] (outcome operation)]
    (case status
      :ok value
      :error (throw value)
      (throw (ex-info "Operation timed out" {})))))

(defn- dispose! [w]
  (when w
    (sp/release-world! w)
    (sp/await-complete w 10000 false)))

(defn- joined? [w]
  (and w (sp/released? w) (sp/complete? w)))

(defn- remember-root [seen model]
  (fn [] (task (deliver seen (sp/current-world)) (sp/await (model)))))

(deftest inference-drivers-release-and-join-owned-roots
  (doseq [[driver run close]
          [[:gfi #(gfi/simulate %) gfi/close!]
           [:importance #(infer/infer-op % {:method :importance :particles 2}) nil]
           [:enumeration enumerate/enumerate nil]
           [:cascade #(cascade/cascade % 2) nil]
           [:chain #(infer/kernel-infer-op % (k/single-site-mh-kernel 1 {}) 1) nil]]
          failure? [false true]]
    (testing (str driver (when failure? " on failure"))
      (let [seen (promise)
            model (remember-root seen (fn [] (task (if failure?
                                                     (throw (ex-info "model failed" {}))
                                                     :done))))]
        (try
          (let [[status value] (outcome (run model))]
            (is (= (if failure? :error :ok) status))
            (when (and (= :ok status) close)
              (value! (close value)))
            (is (joined? (deref seen 0 nil))))
          (finally (dispose! (deref seen 0 nil))))))))

(deftest closing-a-stream-joins-its-owned-root-and-keeps-a-supplied-root
  (doseq [supplied? [false true]]
    (let [root (when supplied? (sp/world))
          seen (promise)
          model (remember-root seen (fn [] (task (infer/sample (dist/flip 0.5) :id :x :stream true))))]
      (try
        (let [step (value! (smc/stream model 2 (when root {:root root})))
              w (deref seen 0 nil)]
          (value! (:close-operation step))
          (if supplied?
            (do (is (identical? root w))
                (is (not (sp/released? root))))
            (is (joined? w))))
        (finally (dispose! (or root (deref seen 0 nil))))))))

(deftest last-stream-fork-to-close-joins-the-shared-root
  (let [seen (promise)
        model (remember-root seen (fn [] (task (infer/sample (dist/flip 0.5) :id :x :stream true))))]
    (try
      (let [first-step (value! (smc/stream model 2))
            forked-step (value! ((:fork first-step)))
            w @seen]
        (value! (:close-operation first-step))
        (is (not (sp/released? w)))
        (value! (:close-operation forked-step))
        (is (joined? w)))
      (finally (dispose! (deref seen 0 nil))))))

(deftest gfi-close-keeps-a-caller-owned-session-root
  (let [root (sp/world)]
    (try
      (let [session (savepoint/open! root)
            t (value! (trace/run session (fn [] (task :done)) (trace/policy)))]
        (value! (gfi/close! t))
        (is (not (sp/released? root))))
      (finally (dispose! root)))))

(deftest ipmcmc-joins-sibling-sweeps-before-reporting-the-first-failure
  (let [started (atom 0)
        first-node (promise)
        sibling (promise)
        cancel (promise)
        failure (ex-info "first sweep failed" {:failure ::first-sweep})
        model (fn []
                (task
                 (let [first? (= 1 (swap! started inc))
                       w (sp/current-world)]
                   (sp/external
                    (fn [ack]
                      (deliver (if first? first-node sibling) [w ack])
                      (fn [] (deliver cancel ack))))
                   (if first? (throw failure) :done))))
        settled (promise)
        run (infer/infer-op model {:method :ipmcmc :particles 2 :iterations 1
                                   :num-nodes 2 :seed 17})]
    (run #(deliver settled [:ok %]) #(deliver settled [:error %]))
    (try
      (let [[_ trigger] (deref first-node 10000 nil)
            [sibling-world _] (deref sibling 10000 nil)]
        (is (some? trigger))
        (is (some? sibling-world))
        (trigger nil)
        (when-let [ack (deref cancel 2000 nil)]
          (is (= ::pending (deref settled 100 ::pending))
              "the cancelled external operation has not acknowledged")
          (ack nil))
        (let [[status error] (deref settled 10000 [:timeout nil])]
          (is (= :error status))
          (is (= ::infer/inference-failed (:type (ex-data error))))
          (is (identical? failure (ex-cause error))))
        (is (realized? cancel))
        (is (joined? sibling-world)))
      (finally
        (doseq [node [first-node sibling]
                :let [[w ack] (deref node 0 nil)]
                :when w]
          (ack nil)
          (dispose! w))))))

(deftest tracked-intervention-policy-sees-the-replayed-prefix
  (let [model (fn []
                (tracked-model []
                               (let [x (infer/sample (dist/flip 1.0) :id :x)]
                                 (infer/sample (dist/flip 1.0) :id :later)
                                 x)))
        t (value! (gfi/simulate model {:seed 19}))
        policy (trace/policy {:keep? true :interventions {:x {:policy #(boolean (:later %))}}})]
    (try
      (let [moved (value! (trace/reexecute t #{:x} policy {:seed 21}))
            replayed (value! (trace/reexecute t #{:x} policy {:seed 21 ::trace/replay? true}))]
        (is (false? (:x (trace/choices replayed))))
        (is (= (trace/choices replayed) (trace/choices moved))))
      (finally
        (value! (gfi/close! t))
        (dispose! (savepoint/root (:trace/session t)))))))

(deftest fork-rejects-options-it-cannot-apply
  (let [caller (sp/world)
        model (fn [] (task :done))]
    (try
      (sp/with-world caller
        (doseq [method [{:method :importance :particles 2}
                        {:method :enumerate}
                        {:method :mh :iterations 1 :chains 1}]
                [opts refused] [[{:world-opts {:systems :none :rights :all :snapshots {}
                                               :unrecognized true :executor nil}}
                                 #{:systems :rights :snapshots :unrecognized :executor}]
                                [{:executor nil} #{:executor}]]]
          (let [[status e] (outcome (fn [resolve reject]
                                      ((infer/infer-op model (merge method {:world-policy :fork} opts))
                                       resolve reject)))]
            (is (= :error status))
            (is (re-find #"(?i)fork.*(world-opts|executor)" (or (ex-message e) "")))
            (is (= refused (set (:options (ex-data e))))))))
      (finally (dispose! caller)))))
