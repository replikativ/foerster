(ns org.replikativ.foerster.verified-observations-test
  (:require [clojure.test :refer [deftest is]]
            [org.replikativ.foerster.analysis :as analysis]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.effects :refer [factor observe sample]]
            [org.replikativ.foerster.measure :as measure]
            [org.replikativ.foerster.moves.involutive :as involutive]
            [org.replikativ.foerster.moves.kernel :as k]
            [org.replikativ.foerster.random :as random]
            [org.replikativ.foerster.runtime.region :as region]
            [org.replikativ.foerster.runtime.trace :as trace]
            [org.replikativ.spindel.core :as sp :refer [task]]
            [org.replikativ.spindel.savepoint :as savepoint]
            [org.replikativ.spindel.trace :as st]))

(defn- await-op [op]
  (let [result (promise)]
    (op #(deliver result [:ok %]) #(deliver result [:error %]))
    (let [[kind value] (deref result 20000 [:timeout nil])]
      (case kind
        :ok value
        :error (throw value)
        :timeout (throw (ex-info "Trace operation timed out" {}))))))

(defn- run [model options]
  (let [root (sp/world)
        session (savepoint/open! root {:seed [29 71]})]
    (try
      (let [trace (await-op (trace/run session model (trace/policy {})
                                       (assoc options :anchor? trace/anchor?)))]
        {:result (:trace/result trace)
         :error (some-> (:trace/error trace) ex-data :type)
         :pending (some-> (:trace/pending trace) :savepoint/address)
         :weight (trace/log-weight trace)
         :entries (mapv #(dissoc % :savepoint) (trace/entries trace))})
      (catch clojure.lang.ExceptionInfo e
        {:error (:type (ex-data e))})
      (finally
        (await-op (savepoint/close-op session))
        (sp/release-world! root)
        (sp/await-complete root 20000 false)))))

(def ^:private mixed-terminal
  (analysis/model [sim reading]
                  (let [physics (sample (dist/flip 0.5) :id :physics)
                        forecast (sp/await (sim physics))
                        bias (sample (dist/flip 0.5) :id :bias)]
                    (observe (dist/normal (+ forecast (if bias 1.0 0.0)) 1.0) reading :id :measurement)
                    [physics forecast bias])))

(defn- flip-choice-kernel [iterations address]
  (k/involutive-kernel
   iterations
   {:propose (fn [_] {:aux (address) :log-q 0.0})
    :log-q (fn [_ _] 0.0)
    :involution (fn [choices site]
                  {:choices {site (not (get choices site))} :aux site :log-jacobian 0.0})
    :check? true}
   {:samples :all}))

(defn- run-kernel [model kernel & [options]]
  (let [root (sp/world)]
    (try
      (sp/with-world root
        (sp/value (infer/kernel-infer model kernel 1 (merge {:seed 71 :inline-observations? true} options))
                  20000 ::timeout))
      (finally
        (sp/release-world! root)
        (is (true? (sp/await-complete root 20000 false)))))))

(defn- verify-mixed-model [world-policy]
  (let [simulations (atom 0)
        attempts (atom 0)
        local (atom 0)
        physical (atom 0)
        local-replay trace/local-replay
        replay trace/replay-sound
        sim (fn [physics]
              (task
               (swap! simulations inc)
               (let [state (sp/atom 0.0)]
                 (when physics (swap! state + 0.5))
                 (sp/sleep 1)
                 @state)))
        kernel (flip-choice-kernel 40 #(if (odd? (swap! attempts inc)) :bias :physics))]
    (with-redefs [trace/local-replay (fn [& args]
                                       (when-let [candidate (apply local-replay args)]
                                         (swap! local inc)
                                         candidate))
                  trace/replay-sound (fn [& args]
                                       (swap! physical inc)
                                       (apply replay args))]
      (let [contexts (measure/get-contexts (run-kernel #(mixed-terminal sim 0.4) kernel
                                                       {:world-policy world-policy}))]
        (is (= 40 (count contexts)))
        (is (= 20 @local @physical))
        (is (= 21 @simulations))
        (doseq [context contexts
                :let [[physics forecast bias] (measure/get-value context)
                      trace (measure/get-trace context)]]
          (is (= (if physics 0.5 0.0) forecast))
          (is (= bias (get-in trace [:bias :value])))
          (is (= (dist/logpdf (dist/normal (+ forecast (if bias 1.0 0.0)) 1.0) 0.4)
                 (get-in trace [:measurement :log-prob]))))))))

(deftest ordinary-model-selects-local-moves-around-an-async-simulator
  (verify-mixed-model :fresh)
  (verify-mixed-model :fork))

(deftest dynamic-single-site-chain-uses-local-evaluation
  (let [model (analysis/model [report]
                              (let [present (sample (dist/flip 0.4) :id :present)
                                    detected (if present (sample (dist/flip 0.7) :id :detected) false)]
                                (observe (dist/flip (if detected 0.8 0.2)) report :id :reported)
                                present))
        local trace/local-replay
        candidates (atom 0)
        kernel (k/single-site-mh-kernel 4200 {:samples :all :burn 200})]
    (with-redefs [trace/local-replay (fn [& args]
                                       (when-let [candidate (apply local args)]
                                         (swap! candidates inc)
                                         candidate))]
      (let [samples (measure/get-contexts (run-kernel #(model true) kernel))
            estimate (/ (count (filter measure/get-value samples)) 4000.0)
            exact (/ (* 0.4 (+ (* 0.7 0.8) (* 0.3 0.2)))
                     (+ (* 0.6 0.2) (* 0.4 (+ (* 0.7 0.8) (* 0.3 0.2)))))]
        (is (= 4200 @candidates))
        (is (< (abs (- estimate exact)) 0.04))))))

(deftest a-nested-model-does-not-skip-its-parent-continuation
  (let [posts (atom 0)
        model (fn []
                (task
                 (let [result (sp/await (mixed-terminal (fn [_] (task 0.0)) 0.4))]
                   (swap! posts inc)
                   (conj result :parent))))
        contexts (with-redefs [trace/local-replay (fn [& _] (throw (AssertionError. "Nested terminal escaped its task")))]
                   (measure/get-contexts (run-kernel model (flip-choice-kernel 12 (constantly :bias)))))]
    (is (= 13 @posts))
    (is (= (repeat 12 :parent) (map (comp peek measure/get-value) contexts)))))

(deftest local-and-world-replay-agree-when-the-branch-changes
  (let [model (analysis/model []
                              (sample (dist/flip 0.6) :id :prefix)
                              (factor -0.25)
                              (let [side (sample (dist/flip 0.5) :id :side)
                                    mean (if side
                                           (sample (dist/normal 0.0 1.0) :id :right)
                                           (sample (dist/normal 0.0 1.0) :id :left))]
                                (observe (dist/normal mean 1.0) 0.4 :id :data)
                                mean))
        root (sp/world)
        session (savepoint/open! root {:seed [29 71]})]
    (try
      (let [initial (await-op (trace/run session model (trace/policy {})
                                         {:anchor? trace/anchor? ::trace/inline-observations? true}))
            side (get (trace/choices initial) :side)
            anchor (region/restart-address initial :side)
            proposal (trace/policy {:keep? true ::region/trusted-draw? true
                                    :draw (fn [site _]
                                            (when (= :side (:savepoint/address site))
                                              {:value (not side) :symmetric? true}))})
            seed [31 73]
            opts {:seed seed ::trace/allow-local? true}
            local (await-op (trace/reexecute initial #{:side} proposal opts))
            replayed (await-op (trace/reexecute initial #{:side} proposal (assoc opts ::trace/replay? true)))
            snapshot (juxt :trace/result trace/legacy-trace trace/log-weight trace/log-joint trace/choices)]
        (is (some? local))
        (is (identical? (:trace/world initial) (:trace/world local)))
        (is (= anchor (::trace/restart local) (::trace/restart replayed)))
        (is (= #{:prefix :side (if side :left :right)} (set (trace/latent-addresses local))))
        (is (= (snapshot local) (snapshot replayed)))
        (is (= (map #(dissoc % :savepoint) (trace/entries local))
               (map #(dissoc % :savepoint) (trace/entries replayed))))
        (is (= (involutive/replay-terms initial local #{})
               (involutive/replay-terms initial replayed #{})))
        (is (= (trace/candidate-stream local :accept #(random/uniform01))
               (trace/candidate-stream replayed :accept #(random/uniform01))))
        (is (= ::trace/detached-copy
               (try
                 (await-op (trace/copy-complete local {}))
                 (catch clojure.lang.ExceptionInfo error (:type (ex-data error))))))
        (st/release! replayed initial)
        (st/release! initial))
      (finally
        (await-op (savepoint/close-op session))
        (sp/release-world! root)
        (is (true? (sp/await-complete root 20000 false)))))))

(deftest compiled-model-preserves-observation-frontiers
  (let [model (analysis/model []
                              (let [x (sample (dist/normal 0.0 1.0) :id :x)]
                                (observe (dist/normal x 1.0) 0.4 :id :first)
                                (observe (dist/normal x 1.0) 0.5 :id :second)))
        frontier (run model {::trace/inline-observations? true
                             :until #(= :first (:savepoint/address %))})]
    (is (= :first (:pending frontier)))
    (is (= [:x :first] (mapv :address (:entries frontier))))))

(deftest compiled-model-preserves-ordinary-scoring-errors
  (let [model (analysis/model []
                              (let [x (sample (dist/normal 0.0 1.0) :id :x)]
                                (observe (dist/normal x 1.0) 0.4 :id :duplicate)
                                (observe (dist/normal x 1.0) 0.5 :id :duplicate)))]
    (is (= :org.replikativ.spindel.trace/duplicate-address (:error (run model {}))))
    (is (= (:error (run model {}))
           (:error (run model {::trace/inline-observations? true}))))))

(deftest an-unverified-proposal-value-uses-ordinary-replay
  (let [model (analysis/model [] (sample (dist/normal 0.0 1.0) :id :x))
        calls (atom 0)
        replay trace/replay-sound
        kernel (k/involutive-kernel
                1
                {:propose (fn [_] {:aux 11.0M :log-q 0.0})
                 :log-q (fn [_ _] 0.0)
                 :involution (fn [choices value]
                               {:choices {:x value} :aux (:x choices) :log-jacobian 0.0})
                 :check? true}
                {:samples :all})]
    (with-redefs [trace/local-replay (fn [& _] (throw (AssertionError. "Unverified value reached local replay")))
                  trace/replay-sound (fn [& args]
                                       (swap! calls inc)
                                       (apply replay args))]
      (is (= 1 (count (measure/get-contexts (run-kernel model kernel)))))
      (is (= 1 @calls)))))

(deftest cancelling-a-local-chain-releases-the-retained-world
  (let [root (sp/world)
        reached (promise)
        replay trace/local-replay
        model (analysis/model [] (sample (dist/flip 0.5) :id :x))
        kernel (assoc (flip-choice-kernel 1000000 (constantly :x)) :samples :final)]
    (try
      (with-redefs [trace/local-replay (fn [& args]
                                         (when-let [candidate (apply replay args)]
                                           (deliver reached (:trace/world candidate))
                                           candidate))]
        (let [chain (sp/with-world root
                      (infer/kernel-infer model kernel 1 {:seed 73 :inline-observations? true}))
              world (deref reached 15000 nil)]
          (is (some? world))
          (sp/cancel-task! chain)
          (is (true? (sp/await-joined chain 20000 false)))
          (when world
            (is (true? (sp/await-complete world 20000 false))))))
      (finally
        (sp/release-world! root)
        (sp/await-complete root 20000 false)))))
