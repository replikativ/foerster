(ns org.replikativ.foerster.world-stores-test
  "External stores of the caller's world under `:world-policy :fork`: every world of an
  inference reads the version of its start, has its own writes and those of its
  ancestor, nothing reaches the caller, and no branch is left."
  (:refer-clojure :exclude [await])
  (:require [clojure.test :refer [deftest is testing]]
            [datahike.api :as d]
            [org.replikativ.foerster.block :as block]
            [org.replikativ.foerster.core :as inference]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.effects :refer [observe sample]]
            [org.replikativ.foerster.measure :as measure]
            [org.replikativ.foerster.moves.kernel :as kernel]
            [org.replikativ.foerster.program :as ip]
            [org.replikativ.foerster.runtime.async :refer [await-op]]
            [org.replikativ.spindel.core :as spindel :refer [task]]
            [org.replikativ.spindel.stores :as stores]
            [org.replikativ.spindel.stores.datahike :as native]))

(defn- datahike-store [conn]
  (if (Boolean/getBoolean "foerster.test.world-versions")
    ((requiring-resolve 'org.replikativ.spindel.stores.yggdrasil/world-store)
     ((requiring-resolve 'yggdrasil.adapters.datahike/create) conn))
    (native/datahike-store conn)))

(defn- values-of [db k] (into #{} (map first) (d/q '[:find ?v :in $ ?k :where [_ ?k ?v]] db k)))
(defn- add! [k v] (fn [conn] (d/transact conn [{k v}]) nil))

(defn- with-caller
  "Calls `f` with a world that has a database with {:start 1} as \"kb\", its connection,
  and its store. In the end no private branch may be left."
  ([f] (with-caller {} f))
  ([world-options f]
   (let [config {:store {:backend :memory :id (random-uuid)} :schema-flexibility :read :keep-history? false}
         _ (d/create-database config) conn (d/connect config) store (datahike-store conn) w (spindel/world world-options)]
     (try
       (d/transact conn [{:start 1}])
       (stores/register! w "kb" store)
       (f w conn store)
       (is (= #{} (values-of @conn :mine)) "nothing reached the canonical branch")
       (let [k (stores/holder w)]
         (testing "what inference made is gone while the caller goes on"
           (is (= {:status :open :anchor (spindel/world-id w)}
                  (loop [n 0] (let [s (stores/status k)] (if (and (:children s) (< n 2000)) (do (Thread/sleep 5) (recur (inc n))) s)))))
           (is (empty? (stores/leftovers store))))
         (stores/close! w)
         (is (= {:status :deleted} (stores/await-closed k 10000))))
       (finally (d/release conn true) (d/delete-database config))))))

(defn- infer! "The values of the posterior of `(run)`, called in a task of `w`." [w run]
  (mapv measure/get-value (measure/get-contexts (spindel/with-world w (spindel/value (task (await-op (run))) 60000 ::timeout)))))

(defn- writer
  "Writes its draw, resamples, and writes again: [the draw, all that it sees]."
  ([] (writer (dist/uniform 0.0 1.0)))
  ([d]
   (task
    (let [u (sample d :id :u)]
      (stores/write "kb" (add! :mine u))
      (observe (dist/normal u 1.0) 0.5 :id :y)
      (stores/write "kb" (add! :mine (- -1.0 u)))
      [u (stores/view "kb" (fn [db] [(values-of db :start) (values-of db :mine)]))]))))

(defn- own-writes? [[u [start mine]]] (and (= #{1} start) (= #{u (- -1.0 u)} mine)))

(def ^:private one-block
  ;; parallel tempering runs a model of one block site: N(0, 1) with reference N(0, 3²)
  (let [lnorm (fn [x mu sd] (dist/logpdf (dist/normal mu sd) x))]
    (block/block {:block/id :b :block/target :complete-conditional :block/latents [{:name :a :shape []}]}
                 {:log-density (fn [th _] (lnorm (first (vec th)) 0.0 1.0))
                  :value+grad (fn [th _] (let [a (first (vec th))] [(lnorm a 0.0 1.0) (double-array [(- a)])]))
                  :sample (fn [_] [(* 3.0 (dist/draw (dist/normal 0.0 1.0)))])
                  :sample-log-density (fn [th _] (lnorm (first (vec th)) 0.0 3.0))})))

(defn- block-writer []
  (task
   (let [[u] (sample (block/block-dist one-block {}) :id :theta :init [0.0])]
     (stores/write "kb" (add! :mine u))
     (stores/write "kb" (add! :mine (- -1.0 u)))
     [u (stores/view "kb" (fn [db] [(values-of db :start) (values-of db :mine)]))])))

(def ^:private methods-with-forks
  {:smc #(inference/smc-infer writer 6 (assoc % :resample-threshold 2.0))
   :enumerate #(inference/infer (fn [] (writer (dist/uniform-discrete 0 3))) (assoc % :method :enumerate))
   :importance #(inference/importance-sampling writer 4 %)
   :mh #(inference/infer writer (assoc % :method :mh :iterations 6 :chains 2))
   ;; u' = 1 - u is symmetric, and the uniform density is flat
   :pmmh #(inference/infer writer (assoc % :method :pmmh :particles 3 :iterations 3 :burn 0 :params #{:u}
                                         :propose (fn [{:keys [u]}] {:theta {:u (- 1.0 u)} :log-ratio 0.0})))
   :pimh #(inference/pimh-infer writer 3 2 %)
   :pgibbs #(inference/pgibbs-infer writer 4 3 %)
   :pgas #(inference/pgas-infer writer 4 3 %)
   :ipmcmc #(inference/ipmcmc-infer writer 3 2 (assoc % :num-nodes 2 :num-csmc-nodes 1))
   :tempered #(inference/tempered-infer writer 4 %)
   :parallel-tempering #(inference/parallel-tempering-infer block-writer 3 (assoc % :rounds 2))
   :bbvi #(inference/bbvi-infer writer 4 2 %)
   :program (fn [options]
              (ip/run options
                      (fn [scope]
                        (task
                         (let [p (await-op (ip/initialize scope (ip/trace-target writer {:world-policy :fork}) 3))
                               p (ip/advance scope p (ip/temperature (:target p) 1.0))
                               p (await-op (ip/resample scope p))
                               p (await-op (ip/move scope p (kernel/single-site-mh-kernel 1)))]
                           (ip/finish scope p))))))})

(deftest every-method-gives-each-world-its-own-version
  (doseq [[method run] methods-with-forks]
    (testing method
      (with-caller
        (fn [w _ _]
          (let [results (infer! w #(run {:world-policy :fork :seed 5}))]
            (is (seq results))
            (is (every? own-writes? results) (pr-str (first (remove own-writes? results))))))))))

(deftest inference-sees-the-version-of-its-start
  (with-caller
    (fn [w conn _]
      (d/transact conn [{:start 2}])
      (let [reader (fn [] (task (let [u (sample (dist/uniform 0.0 1.0) :id :u)]
                                  (observe (dist/normal u 1.0) 0.5 :id :y)
                                  (stores/view "kb" #(values-of % :start)))))
            see #(set (infer! w (fn [] (inference/smc-infer reader 3 {:world-policy :fork :seed 7}))))]
        (is (= #{#{1}} (see)) "the caller's, not the canonical branch's")
        (stores/refresh! w)
        (is (= #{#{1 2}} (see)))))))

(deftest a-failing-or-cancelled-inference-leaves-nothing
  (with-caller
    (fn [w _ _]
      (let [n (atom 0)
            failing (fn [] (task (let [u (sample (dist/uniform 0.0 1.0) :id :u)]
                                   (stores/write "kb" (add! :mine u))
                                   (when (= 3 (swap! n inc)) (throw (ex-info "model" {:type ::model})))
                                   u)))]
        (is (thrown? Throwable (infer! w #(inference/smc-infer failing 4 {:world-policy :fork :seed 7})))))
      (let [begun (promise) go (promise)
            waiting (fn [] (task (stores/write "kb" (fn [conn] (deliver begun true) @go (d/transact conn [{:mine 0}]) nil))))
            h (spindel/with-world w (task (await-op (inference/smc-infer waiting 2 {:world-policy :fork :seed 7}))))]
        (is (true? (deref begun 10000 ::timeout)))
        (spindel/cancel-task! h)
        (is (pos? (count (:children (stores/status (stores/holder w))))) "not before the function has ended")
        (deliver go true)))))

(deftest one-thread-for-the-world
  (testing "store access does not take the world's only thread"
    (let [pool (java.util.concurrent.Executors/newSingleThreadExecutor)]
      (try (with-caller {:executor pool}
             (fn [w _ _] (is (every? own-writes? (infer! w #(inference/smc-infer writer 6 {:world-policy :fork :seed 7 :resample-threshold 2.0}))))))
           (finally (.shutdown pool))))))

(deftest durable-set-through-resampling
  (when (Boolean/getBoolean "foerster.test.world-versions")
    (let [make-set (requiring-resolve 'yggdrasil.convergent.gset/gset)
          insert (requiring-resolve 'yggdrasil.convergent.gset/conj)
          elements (requiring-resolve 'yggdrasil.convergent.gset/elements)
          provider (requiring-resolve 'org.replikativ.spindel.stores.yggdrasil/world-store)
          store (provider (make-set "draws") {:exclusive? true})
          world (spindel/world)
          put (fn [x] (fn [state] (swap! state insert x) nil))
          particle (fn []
                     (task
                      (let [u (sample (dist/uniform 0.0 1.0) :id :u)]
                        (stores/write "draws" (put u))
                        (observe (dist/normal u 1.0) 0.5 :id :y)
                        (stores/write "draws" (put (- -1.0 u)))
                        [u (stores/view "draws" elements)])))]
      (stores/register! world "draws" store)
      (try
        (let [results (infer! world #(inference/smc-infer particle 8 {:world-policy :fork :seed 5
                                                                      :resample-threshold 2.0}))]
          (is (seq results))
          (doseq [[u seen] results]
            (is (= #{u (- -1.0 u)} seen)))
          (is (empty? (stores/view-in world "draws" elements))))
        (finally
          (is (= :deleted (:status (stores/await-closed (stores/close! world) 10000))))))
      (is (empty? (stores/leftovers store))))))
