(ns comparison.ladder-ordered
  "Differential audit only. Never used to dispatch inference."
  (:require [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.inference.planning :as planning]
            [org.replikativ.foerster.ordered.plan :as plan]
            [org.replikativ.foerster.ordered.numeric :as numeric]
            [org.replikativ.foerster.ordered.residual :as residual]
            [org.replikativ.foerster.ordered.score :as score]
            [org.replikativ.foerster.ordered.complete :as complete]
            [org.replikativ.foerster.runtime.async :as async]
            [org.replikativ.foerster.runtime.trace :as trace]
            [org.replikativ.spindel.core :as sp]
            [org.replikativ.spindel.savepoint :as savepoint]))

(load-file "experiments/comparison/ladder/foerster.clj")

(defn- wait-op [op]
  (let [p (promise)]
    ((async/op-of op) #(deliver p [:ok %]) #(deliver p [:error %]))
    (let [[k v] (deref p 60000 [:timeout])]
      (case k :ok v :error (throw v) :timeout (throw (ex-info "Trace timeout" {}))))))

(defn- reference [app seed]
  (let [root (sp/world)
        session (savepoint/open! root {:seed [91 seed]})]
    (try
      (let [t (wait-op (trace/run session app (trace/policy {:init? true}) {:anchor? trace/anchor?}))]
        (when (:trace/error t) (throw (:trace/error t)))
        {:choices (trace/choices t) :joint (trace/log-joint t) :result (:trace/result t)
         :events (mapv (fn [addr] [addr (get-in t [:trace/entries addr :note :log-prob])]) (:trace/order t))})
      (finally
        (wait-op (savepoint/close-op session))
        (sp/release-world! root)
        (when-not (sp/await-complete root 30000 false) (throw (ex-info "Live world" {})))))))

(defn- check [app prepared {:keys [name level]}]
  (let [decision (planning/plan app :rmh {})
        numerical? (boolean (#{"decay" "golf" "counts" "tracking" "volatility" "radon"} name))
        entries (:entries (plan/explain prepared))
        fences (filterv #(= :boundary (:kind %)) entries)
        [entry inputs] (when (empty? fences) (plan/whole prepared))
        segments (when entry
                   (try (residual/specialize @(:score entry) inputs 100000)
                        (catch clojure.lang.ExceptionInfo e (or (:reason (ex-data e)) (throw e)))))
        dense (try (complete/plan prepared)
                   (catch clojure.lang.ExceptionInfo e (or (:reason (ex-data e)) (throw e))))]
    (when-not (= numerical? (map? dense))
      (throw (ex-info "Unexpected dense admission" {:case name :level level :reason (when-not (map? dense) dense)})))
    (when (seq fences)
      (throw (ex-info "Missing ordered coverage" {:case name :level level :fences fences})))
    (when (and numerical?
               (not (vector? segments)))
      (throw (ex-info "Lost numerical coverage" {:case name :level level :reason segments})))
    (let [compiled (when (and (= level "small") (= :compiled (:backend decision)))
                     (planning/materialize decision))]
      (doseq [seed [1 2 3]]
        (let [{:keys [choices events joint result]} (reference app seed)
              actual (score/evaluate @(:score entry) inputs choices)]
          (when-not (and (= result (:result actual)) (= joint (:joint actual))
                         (= events (mapv (juxt :address :score) (:events actual))))
            (throw (ex-info "Ordered mismatch" {:case name :level level :seed seed})))
          (when (map? dense)
            (let [addresses (mapv :address (filter #(= :sample (:kind %)) (:events actual)))
                  q (mapv choices addresses)]
              (when-not (and (= addresses (:addresses dense))
                             (= result ((:result dense) ((:decode dense) q))))
                (throw (ex-info "Dense mismatch" {:case name :level level :seed seed})))))
          (when (vector? segments)
            (let [q (mapv choices (:addresses (first segments)))
                  value (numeric/interpret-series segments q)]
              (when-not (< (abs (- value joint)) 1e-8)
                (throw (ex-info "Numerical mismatch" {:case name :seed seed})))))
          (when compiled
            (let [q (double-array (map choices (:addresses compiled)))]
              (when-not (and (= result ((:result compiled) q))
                             (< (abs (- joint ((:log-density compiled) q))) 1e-8))
                (throw (ex-info "JVM mismatch" {:case name :seed seed}))))))))
    (println level name (:backend decision) :matched
             (if (vector? segments) :matched segments) (if (map? dense) :eligible dense))))

(defn -main [path]
  (try
    (let [rows (comparison.ladder-inputs/read-cases path)
          grid (for [model (keys comparison.ladder/models) level ["small" "medium" "large"]] [model level])]
      (when-not (= (frequencies grid) (frequencies (map (juxt :name :level) rows)))
        (throw (ex-info "Incomplete or duplicate benchmark fixtures" {})))
      (doseq [[id cases] (group-by :name rows)]
        (let [application #(apply a/application (comparison.ladder/models id) (:args %))
              prepared (plan/prepare (application (first cases)))]
          (doseq [fixture cases]
            (let [app (application fixture)]
              (check app (plan/rebind prepared app) fixture))))))
    (finally (shutdown-agents))))
