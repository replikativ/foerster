(ns org.replikativ.foerster.trace-test
  "The inference layer over savepoint traces, through its own API."
  (:require [is.simm.partial-cps.async :as pcps]
            [org.replikativ.foerster.runtime.async :as async]
            [clojure.test :refer [deftest is testing]]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.spindel.savepoint :as sp]
            [org.replikativ.foerster.random :as random]
            [org.replikativ.spindel.trace :as trace]
            [org.replikativ.foerster.runtime.trace :as itrace]
            [org.replikativ.foerster.effects :refer [sample observe factor]]
            [org.replikativ.spindel.core :as spindel :refer [task]]
            [org.replikativ.spindel.impl.engine :as engine]
            [org.replikativ.foerster.dist :as dist]))

(defn- await-cps [operation]
  (let [result (promise)]
    ((async/op-of operation) #(deliver result [:ok %]) #(deliver result [:error %]))
    (let [outcome (deref result 20000 ::timeout)]
      (when (= ::timeout outcome)
        (throw (ex-info "CPS operation timed out" {})))
      (if (= :ok (first outcome)) (second outcome) (throw (second outcome))))))

(defmacro ^:private with-session [[root session] & body]
  `(let [~root (spindel/world)
         ~session (sp/open! ~root {:seed (random/fresh-seed)})]
     (try
       ~@body
       (finally
         (await-cps (sp/close-op ~session))
         (spindel/release-world! ~root)))))

(defn- model []
  (task
   (let [x (sample (dist/normal 0.0 1.0) :id :x)
         z (sample (dist/normal x 1.0) :id :z)]
     (observe (dist/normal z 1.0) 3.0 :id :y)
     (factor -0.5)
     [x z])))

(defn- log-normal [v mean sd]
  (dist/logpdf (dist/normal mean sd) v))

(defn- inline-model []
  (task
   (observe (dist/normal 0.0 1.0) 0.3 :id :prefix)
   (let [branch (sample (dist/flip 0.5) :id :branch)
         x (spindel/await (task (sample (dist/normal 0.0 1.0) :id :x)))]
     (when branch
       (observe (dist/normal x 1.0) 0.5 :id :conditional))
     (observe (dist/flip 0.5) true :id :discrete)
     (observe (dist/normal x 1.0) 0.0 :id :y))))

(deftest inline-observations-through-a-public-chain
  (let [publish sp/publish-op
        published (atom #{})]
    (with-redefs [sp/publish-op (fn [site payload address]
                                  (when (:observed? payload) (swap! published conj address))
                                  (publish site payload address))]
      (let [run (fn [inline?]
                  (let [root (spindel/world)]
                    (try
                      (spindel/with-world root
                        (let [posterior (spindel/value
                                         (infer/infer inline-model
                                                      {:method :mh :chains 1 :iterations 40 :seed 17
                                                       :inline-observations? inline?})
                                         20000 ::timeout)]
                          (is (= 40 (count (m/get-contexts posterior))))
                          (mapv (juxt m/get-value (comp #(into {} %) m/get-trace))
                                (m/get-contexts posterior))))
                      (finally (spindel/release-world! root)))))
            expected (run false)]
        (is (= #{:prefix :conditional :discrete :y} @published))
        (reset! published #{})
        (is (= expected (run true)))
        (is (= #{:discrete} @published))))))

(deftest inline-recording-preserves-trace-entries-and-replay-frontiers
  (let [run (fn [inline?]
              (with-session [root session]
                (let [opts {:anchor? itrace/anchor? ::itrace/inline-observations? inline?}
                      policy (itrace/policy {:constraints {:branch true :x 0.3}})
                      initial (await-cps (itrace/run session inline-model policy opts))
                      replay (fn [options policy-opts]
                               (itrace/replay-sound initial :branch
                                                    (itrace/policy (merge {:constraints {:branch true :x 0.3}}
                                                                          policy-opts))
                                                    (merge opts options)))
                      summary (fn [t]
                                [(:trace/result t) (itrace/log-weight t)
                                 (mapv #(dissoc % :savepoint) (itrace/entries t))])
                      complete (await-cps (replay nil nil))
                      tempered (await-cps (replay nil {:temperature 0.25}))
                      intervened (await-cps (replay nil {:interventions {:conditional 0.7}}))
                      to-frontier (replay {:until #(= :conditional (:savepoint/address %))} nil)
                      frontiers (repeatedly 2 #(await-cps to-frontier))]
                  (is (nil? (:trace/error initial)))
                  (is (nil? (:trace/error complete)))
                  (doseq [frontier frontiers]
                    (is (= :conditional (:savepoint/address (:trace/pending frontier))))
                    (is (= [:prefix :branch :x :conditional] (:trace/order frontier))))
                  (mapv summary (into [initial complete tempered intervened] frontiers)))))]
    (is (= (run false) (run true)))))

(deftest assess-is-the-hand-computed-log-joint
  (with-session [root session]
    (let [t (await-cps (trace/run session
                                  model
                                  (itrace/policy {:constraints {:x 0.5 :z 2.0}})))
          expected (+ (log-normal 0.5 0.0 1.0)
                      (log-normal 2.0 0.5 1.0)
                      (log-normal 3.0 2.0 1.0)
                      -0.5)]
      (is (= [0.5 2.0] (:trace/result t)))
      (is (< (Math/abs (- expected (itrace/log-joint t))) 1e-9))
      (testing "with everything fixed the weight is the joint"
        (is (< (Math/abs (- expected (itrace/log-weight t))) 1e-9)))
      (is (empty? (itrace/latent-addresses t))))))

(deftest forward-simulation-weighs-by-the-likelihood
  (with-session [root session]
    (let [t (await-cps (trace/run session
                                  model
                                  (itrace/policy)))
          [_ z] (:trace/result t)]
      (is (= [:x :z] (itrace/latent-addresses t)))
      (is (< (Math/abs (- (+ (log-normal 3.0 z 1.0) -0.5) (itrace/log-weight t))) 1e-9))
      (testing "every site has its density, sampled ones included"
        (is (every? (comp number? :log-prob :note) (itrace/entries t)))))))

(deftest a-chain-repeats-its-conditioning-in-every-move
  ;; x ~ N(0,1), z | x ~ N(x,1) fixed at 3  =>  x | z ~ N(1.5, 1/2)
  (let [finals
        (mapv (fn [seed]
                (random/set-seed! (long seed))
                (with-session [root session]
                  (let [constraints {:z 3.0}
                        initial (await-cps (trace/run session
                                                      model
                                                      (itrace/policy {:constraints constraints})))
                        {final :trace} (await-cps (itrace/mh-chain initial 60
                                                                   {:constraints constraints}))]
                    (is (= [:x] (itrace/latent-addresses final)))
                    (is (= 3.0 (second (:trace/result final))))
                    (first (:trace/result final)))))
              (range 1 81))
        mean (/ (reduce + finals) (count finals))]
    (is (< (Math/abs (- mean 1.5)) 0.25) (str "x mean " mean))))

(deftest a-block-moves-together
  (with-session [root session]
    (let [initial (await-cps (trace/run session
                                        model
                                        (itrace/policy)))
          both (fn [_ _] {:targets #{:x :z} :log-selection (constantly 0.0)})
          moved (atom nil)]
      (await-cps (itrace/mh-chain initial 30
                                  {:select both
                                   :on-step (fn [{:keys [accepted? trace]}]
                                              (when accepted? (reset! moved trace)))}))
      (is (some? @moved) "some block move was accepted")
      (let [[x z] (:trace/result initial)
            [x' z'] (:trace/result @moved)]
        (is (and (not= x x') (not= z z')) "both targets were proposed")))))

(deftest a-malformed-proposal-is-an-error-not-a-null-pointer
  (with-session [root session]
    (let [initial (await-cps (trace/run session
                                        model
                                        (itrace/policy)))
          outcome (try (await-cps (itrace/mh-step initial {:propose (fn [_ _] {:value 1.0})}))
                       (catch Throwable error error))]
      (is (= ::itrace/malformed-proposal (:type (ex-data outcome)))))))

(deftest a-chain-holds-the-worlds-of-one-trace
  ;; Every move forks a world per site it reruns. Whatever the move's outcome,
  ;; the loser's worlds go back, the proposal's own world included (it is
  ;; released from inside its own terminal handler).
  (with-session [root session]
    (let [initial (await-cps (trace/run session
                                        model
                                        (itrace/policy)))
          sites (count (:trace/order initial))
          {:keys [accepted]} (await-cps (itrace/mh-chain initial 150 nil))
          handles #(sp/live-world-count session)]
      (is (< 10 accepted 140) "both outcomes happened")
      (loop [tries 0]
        (when (and (< tries 100) (> (handles) (+ sites 2)))
          (Thread/sleep 20)
          (recur (inc tries))))
      (is (<= (handles) (+ sites 2)) (str (handles) " worlds for " sites " sites")))))

(deftest a-run-ending-as-it-starts-settles-its-driver
  ;; the session's root is released after the run's task was created and
  ;; before its end is watched: the end is delivered as `sp/start!` watches
  ;; it, synchronously, inside the driver's trampoline, at a site that
  ;; returns nothing to it. The driver, a partial-cps block, must still
  ;; continue (a cancelled tempered SMC never joined while the savepoint
  ;; layer dropped that continuation; spindel#403). The program publishes
  ;; no savepoint, so no handler on another thread settles the run first.
  (let [root (spindel/world)
        session (sp/open! root {:seed 1})
        observe! spindel/observe!
        armed (atom true)
        result (promise)
        driver (pcps/async
                (let [outcome (try [:ok (pcps/await (itrace/run session #(task :done) (itrace/policy {})))]
                                   (catch Throwable e [:error e]))]
                  ;; the driver goes on into an operation of its own with
                  ;; a loop (as a scope's release does): its `recur` is a
                  ;; Thunk for the trampoline running it
                  (pcps/await (pcps/async
                               (loop [i 0]
                                 (when (< i 2)
                                   (pcps/await (fn [resolve _] (resolve nil)))
                                   (recur (inc i))))))
                  outcome))]
    ;; the trace driver is spindel's own code: it calls the engine's observe!
    (with-redefs-fn {#'engine/observe! (fn [h cb]
                                         (when (compare-and-set! armed true false)
                                           (spindel/release-world! root)
                                           (loop [n 0] (when (and (not (spindel/released? root)) (< n 400))
                                                         (Thread/sleep 5) (recur (inc n)))))
                                         (observe! h cb))}
      #(driver (fn [v] (deliver result v)) (fn [e] (deliver result [:rejected e]))))
    (is (false? @armed) "the release was injected")
    (let [[k e] (deref result 5000 [::timeout])]
      (is (= :error k))
      (is (= ::spindel/released (:type (ex-data e)))))))
