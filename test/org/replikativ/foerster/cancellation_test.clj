(ns org.replikativ.foerster.cancellation-test
  "Cancelling a public inference task stops its work: every world the
  inference created is released, no model run starts once the driver has
  noticed, and the driver settles (`foerster.runtime.lifetime`)."
  (:require [clojure.test :refer [deftest is testing]]
            [is.simm.partial-cps.async :as pcps]
            [is.simm.partial-cps.runtime :as cps-runtime]
            [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.analysis.derive :as derive]
            [org.replikativ.foerster.core :as inference]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.effects :refer [observe sample]]
            [org.replikativ.foerster.moves.kernel :as kernel]
            [org.replikativ.foerster.inference.cascade :as cascade]
            [org.replikativ.foerster.inference.smc :as smc]
            [org.replikativ.foerster.runtime.async :refer [await-op]]
            [org.replikativ.foerster.runtime.canonical :as canonical]
            [org.replikativ.foerster.runtime.lifetime :as lifetime]
            [org.replikativ.spindel.core :as spindel :refer [task]]
            [org.replikativ.spindel.impl.engine :as engine]
            [org.replikativ.spindel.savepoint :as sp]))

(defn- released? [w]
  (try (spindel/get-in-world w [::probe]) false
       (catch clojure.lang.ExceptionInfo e (= ::spindel/released (:type (ex-data e))))))

(defn- wait-until [ms f]
  (let [end (+ (System/currentTimeMillis) ms)]
    (loop [] (cond (f) true (> (System/currentTimeMillis) end) false :else (do (Thread/sleep 10) (recur))))))

(defmacro ^:private capturing-worlds
  "Run `body` with every world and host fork made meanwhile in `worlds`, held
  weakly (a collected world was released)."
  [[worlds] & body]
  `(let [~worlds (atom [])
         world# spindel/world
         fork# spindel/fork!
         keep# (fn [w#] (swap! ~worlds conj (java.lang.ref.WeakReference. w#)) w#)]
     ;; the facade's vars for foerster's calls, the engine's for spindel's own
     (with-redefs [spindel/world (fn [& args#] (keep# (apply world# args#)))
                   spindel/fork! (fn [& args#] (keep# (apply fork# args#)))
                   engine/world (fn [& args#] (keep# (apply world# args#)))
                   engine/fork! (fn [& args#] (keep# (apply fork# args#)))]
       ~@body)))

(defn- live [refs] (keep #(.get ^java.lang.ref.WeakReference %) refs))

(defn- model
  "Twenty sites, one observation each, a little wait at each; counts the
  steps every run of it takes, in whatever world, in `steps`."
  [steps]
  (fn []
    (task
     (loop [i 0 x 0.0]
       (if (= i 20)
         x
         (let [x (sample (dist/normal x 1.0) :id [:x i])]
           (spindel/sleep 2)
           (swap! steps inc)
           (observe (dist/normal x 1.0) 0.0 :id [:y i])
           (recur (inc i) x)))))))

(def ^:private particle-methods
  ;; sizes no test waits for: inference is cancelled long before it ends
  {:smc #(inference/smc-infer %1 100 %2)
   :importance #(inference/importance-sampling %1 2000 %2)
   :tempered #(inference/tempered-infer %1 100 %2)
   :mh #(inference/kernel-infer %1 (kernel/single-site-mh-kernel 100000 {:samples :final}) 2 %2)
   :inline-mh #(inference/kernel-infer %1 (kernel/single-site-mh-kernel 100000 {:samples :final}) 2
                                       (assoc %2 :inline-observations? true))
   :pimh #(inference/pimh-infer %1 10 10000 %2)
   :pgibbs #(inference/pgibbs-infer %1 10 10000 %2)
   :pgas #(inference/pgas-infer %1 10 10000 %2)
   :ipmcmc #(inference/ipmcmc-infer %1 10 10000 (assoc %2 :num-nodes 2 :num-csmc-nodes 1))
   :bbvi #(inference/bbvi-infer %1 10 10000 %2)})

(defn- cancel-mid-run
  "Starts `run` in a caller world, cancels its task once its model ran a
  few times, and reports what happened after."
  [run policy]
  (let [caller (spindel/world)
        starts (atom 0)]
    (try
      (capturing-worlds [worlds]
                        (let [t (spindel/with-world caller (task (await-op (run (model starts) {:world-policy policy}))))
                              started? (wait-until 20000 #(>= @starts 50))]
                          (spindel/cancel-task! t)
                          (let [outcome (try (spindel/value t 5000 ::timed-out) (catch Exception e (if (spindel/cancelled? e) ::cancelled e)))
                ;; the driver notices at its next await or loop head
                                _ (Thread/sleep 300)
                                at-rest @starts
                                _ (Thread/sleep 700)
                                made @worlds]
                            {:started? started?
                             :outcome outcome
                             :quiet? (= at-rest @starts)
                             :released? (wait-until 5000 #(every? released? (remove #{caller} (live made))))
                             :worlds (count made)})))
      (finally (spindel/release-world! caller)))))

(deftest cancelling-stops-every-method
  (doseq [[method run] (sort-by key particle-methods)
          policy [:fresh :fork]]
    (testing (str method " " policy)
      (let [{:keys [started? outcome quiet? released? worlds]} (cancel-mid-run run policy)]
        (is started? "the model ran before the cancellation")
        (is (= ::cancelled outcome))
        (is quiet? "no model step is taken after the driver noticed")
        (is (pos? worlds))
        (is released? "every world the inference made is released")))))

(deftest a-nested-inference-is-cancelled-with-its-outer-one
  ;; an inference awaited inside a model body runs under that body's task:
  ;; releasing the outer particle's world cancels it
  (let [caller (spindel/world)
        inner-starts (atom 0)]
    (try
      (let [t (spindel/with-world caller
                (task (await-op (inference/smc-infer
                                 (fn [] (task (await-op (inference/smc-infer (model inner-starts) 20))))
                                 2))))]
        (is (wait-until 20000 #(>= @inner-starts 50)))
        (spindel/cancel-task! t)
        (Thread/sleep 300)
        (let [at-rest @inner-starts]
          (Thread/sleep 700)
          (is (= at-rest @inner-starts) "the inner inference stopped too")))
      (finally (spindel/release-world! caller)))))

(defn- cancel-between-end-and-delivery
  "Starts the operation `(start opts)` and cancels its task at the first
  end of a model run of this inference that the savepoint layer is about to
  deliver (a session whose root world it created), then lets the delivery
  go on once that run's world is released: the cancellation lands after the
  run returned and before its handler read its world. Returns {:forced?
  :joined?}: whether that world was released before the delivery went on
  (the interleaving happened) and whether the task joined, its driver
  settled (the task itself is cancelled at once)."
  [start policy]
  (let [caller (spindel/world)
        t (promise)
        cancelled? (atom false)
        forced? (promise)
        dispatch @#'sp/dispatch-terminal!
        mine (java.util.Collections/newSetFromMap (java.util.WeakHashMap.))
        world spindel/world
        fork spindel/fork!]
    (try
      (with-redefs-fn {#'spindel/world (fn [& args] (let [w (apply world args)] (locking mine (.add mine w)) w))
                       #'spindel/fork! (fn [& args] (let [w (apply fork args)] (locking mine (.add mine w)) w))
                       #'engine/world (fn [& args] (let [w (apply world args)] (locking mine (.add mine w)) w))
                       #'engine/fork! (fn [& args] (let [w (apply fork args)] (locking mine (.add mine w)) w))
                       #'sp/dispatch-terminal!
                       (fn [s w hs site payload]
                         (when (and (locking mine (.contains mine (sp/root s)))
                                    (compare-and-set! cancelled? false true))
                           (spindel/cancel-task! @t)
                           (deliver forced? (wait-until 5000 #(spindel/released? w))))
                         (dispatch s w hs site payload))}
        #(do (deliver t (spindel/with-world caller
                          (task (await-op (start {:world-policy policy})))))
             ;; The first result can follow thousands of model runs. Start the
             ;; join deadline after cancellation has reached the target world.
             (let [forced (deref forced? 30000 ::not-forced)
                   joined? (true? (spindel/await-joined @t 10000 ::not-joined))]
               {:joined? joined? :forced? forced})))
      (finally (spindel/release-world! caller)))))

(def ^:private enumerated
  ;; z is summed out (`:enumerate`): each value is scored in a fork of the
  ;; particle, which runs to the model's end
  (a/model []
           (let [z (sample (dist/flip 0.3) :id :z)]
             (observe (dist/normal (if z 1.0 -1.0) 1.0) 0.5 :id :y)
             z)))

(deftest a-cancellation-between-a-run-end-and-its-delivery-settles
  ;; the lifetime releases the run's world after its model returned and
  ;; before the result was delivered: the driver still settles. One chain:
  ;; with two, the other chain's failure would settle the driver.
  (doseq [[method run] (sort-by key (assoc particle-methods
                                           :mh-one-chain #(inference/kernel-infer %1 (kernel/single-site-mh-kernel 100000 {:samples :final}) 1 %2)))
          policy [:fresh :fork]]
    (testing (str method " " policy)
      (is (= {:forced? true :joined? true}
             (cancel-between-end-and-delivery #(run (model (atom 0)) %) policy)))))
  ;; SMC with `:enumerate` (`foerster.inference.smc/smc` under the lifetime
  ;; of `with-frozen-caller`; the public entries do not take it): the first
  ;; end is a scoring fork's, whose world the cancellation releases. The
  ;; particle's own end settles the driver here; that the enumeration
  ;; settles too is derive-test/scoring-settles-when-its-forks-are-released
  (testing "smc :enumerate"
    (let [plan (derive/plan (a/graph-of enumerated))]
      (is (= {:forced? true :joined? true}
             (cancel-between-end-and-delivery
              (fn [opts] (canonical/with-frozen-caller
                           opts #(smc/smc (fn [] (enumerated)) 50 (assoc (dissoc % :world-policy) :enumerate plan))))
              :fresh))))))

(defn- cancel-while-parked
  "Starts the operation `(start opts)` and cancels its task at the first
  resume, in place, of a savepoint of this inference (a session whose root
  world it created): the resume goes on only once that savepoint's world
  is released. Spindel's T21 wind-down cancels the run parked there: its
  publication ends (no longer pending) and the resume does nothing, so
  only the end the release delivers can settle the driver. Returns
  {:forced? :joined?}: whether the parked run's publication had ended
  when the resume went on, and whether the task joined, its driver
  settled."
  [start policy]
  (let [caller (spindel/world)
        t (promise)
        cancelled? (atom false)
        forced? (promise)
        resume sp/resume!
        mine (java.util.Collections/newSetFromMap (java.util.WeakHashMap.))
        world spindel/world
        fork spindel/fork!]
    (try
      (with-redefs-fn {#'spindel/world (fn [& args] (let [w (apply world args)] (locking mine (.add mine w)) w))
                       #'spindel/fork! (fn [& args] (let [w (apply fork args)] (locking mine (.add mine w)) w))
                       #'engine/world (fn [& args] (let [w (apply world args)] (locking mine (.add mine w)) w))
                       #'engine/fork! (fn [& args] (let [w (apply fork args)] (locking mine (.add mine w)) w))
                       #'sp/resume!
                       (fn [s v]
                         (when (and (nil? (::sp/instance s))
                                    (locking mine (.contains mine (sp/root (::sp/session s))))
                                    (compare-and-set! cancelled? false true))
                           (spindel/cancel-task! @t)
                           (deliver forced? (and (wait-until 5000 #(spindel/released? (:savepoint/world s)))
                                                 (not (sp/pending? s)))))
                         (resume s v))}
        #(do (deliver t (spindel/with-world caller
                          (task (await-op (start {:world-policy policy})))))
             (let [joined? (true? (spindel/await-joined @t 10000 ::not-joined))]
               {:joined? joined? :forced? (deref forced? 6000 nil)})))
      (finally (spindel/release-world! caller)))))

(def ^:private finite
  (a/model []
           (let [z (sample (dist/flip 0.3) :id :z)
                 u (sample (dist/flip 0.6) :id :u)]
             (observe (dist/normal (if z 1.0 -1.0) 1.0) 0.5 :id :y)
             (observe (dist/normal (if u 1.0 -1.0) 1.0) 0.2 :id :v)
             [z u])))

(deftest a-cancellation-while-a-run-is-parked-settles
  ;; spindel#405: releasing a world cancels the runs parked at its
  ;; savepoints, and a resume after that does nothing. The release reaches
  ;; each driver's abandoned handler as ::released (T21 revokes the end's
  ;; observer before its wind-down cancels the run), which fails the
  ;; inference: a driver waiting for that run's next site or end settles.
  (doseq [[method run] (sort-by key particle-methods)
          policy [:fresh :fork]]
    (testing (str method " " policy)
      (is (= {:forced? true :joined? true}
             (cancel-while-parked #(run (model (atom 0)) %) policy)))))
  (doseq [policy [:fresh :fork]]
    (testing (str "enumerate " policy)
      (is (= {:forced? true :joined? true}
             (cancel-while-parked #(inference/infer finite (assoc % :method :enumerate)) policy)))))
  (testing "cascade"
    (is (= {:forced? true :joined? true}
           (cancel-while-parked
            (fn [opts] (canonical/with-frozen-caller
                         opts #(cascade/cascade (fn [] (finite)) 20 (dissoc % :world-policy))))
            :fresh))))
  (testing "smc :enumerate"
    (let [plan (derive/plan (a/graph-of finite))]
      (is (= {:forced? true :joined? true}
             (cancel-while-parked
              (fn [opts] (canonical/with-frozen-caller
                           opts #(smc/smc (fn [] (finite)) 20 (assoc (dissoc % :world-policy) :enumerate plan))))
              :fresh))))))

(deftest cancelled-inference-joins-after-the-particle-exits
  (doseq [policy [:fresh :fork]]
    (let [caller (spindel/world)
          parked (promise)
          cancelling (promise)
          joined (promise)
          handle (spindel/with-world caller
                   (task
                    (await-op
                     (inference/smc-infer
                      (fn []
                        (task
                         (let [world (spindel/current-world)]
                           (spindel/external
                            (fn [ack]
                              (deliver parked [world ack])
                              #(deliver cancelling true))))))
                      1 {:world-policy policy}))))]
      (try
        (let [[particle acknowledge] (deref parked 10000 nil)]
          (is (some? particle))
          (when acknowledge
            (try
              (spindel/on-joined handle #(deliver joined (spindel/complete? particle)))
              (spindel/cancel-task! handle)
              (is (= true (deref cancelling 10000 ::timeout)))
              (is (false? (spindel/complete? particle)))
              (is (= ::pending (spindel/await-joined handle 200 ::pending)))
              (finally (acknowledge nil)))
            (is (= true (deref joined 10000 ::timeout)))
            (is (false? (spindel/released? caller)))))
        (finally
          (spindel/release-world! caller)
          (is (true? (spindel/await-complete caller 10000 false))))))))

(deftest last-admission-drives-a-queued-join-continuation
  (let [life (lifetime/create)
        opts (lifetime/with {} life)
        joined (atom false)]
    (pcps/with-trampoline
      (lifetime/with-admission opts
        (fn []
          (lifetime/cancel! life)
          ((lifetime/finish-op life)
           (fn [_] (cps-runtime/->thunk #(reset! joined true)))
           (fn [error] (throw error)))
          (is (false? @joined)))))
    (is (true? @joined))))
