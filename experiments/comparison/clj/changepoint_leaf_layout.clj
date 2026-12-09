(load-file "experiments/comparison/clj/changepoint.clj")
(require '[clojure.data.json :as json]
         '[org.replikativ.foerster.dist :as dist]
         '[org.replikativ.foerster.effects :refer [observe sample]]
         '[org.replikativ.foerster.runtime.execution :as execution]
         '[org.replikativ.spindel.core :as sp :refer [task]])
(import '[java.util.concurrent.atomic LongAdder])

(defn local-leaves [ys lo hi node split-prior leaf-prior obs-sd]
  (task
   (if (and (> (- hi lo) 1) (sample split-prior :id [:split node]))
     (let [mid (quot (+ lo hi) 2)
           left (sp/await (local-leaves ys lo mid (* 2 node) split-prior leaf-prior obs-sd))
           right (sp/await (local-leaves ys mid hi (inc (* 2 node)) split-prior leaf-prior obs-sd))]
       (+ left right))
     (let [mean (sample leaf-prior :id [:mean node])
           likelihood (dist/normal mean obs-sd)]
       (doseq [i (range lo hi)]
         (observe likelihood (nth ys i) :id [:y i]))
       1))))

(defn local-model [ys p leaf-sd obs-sd]
  (let [split-prior (dist/flip p)
        leaf-prior (dist/normal 0.0 leaf-sd)]
    (task
     (dec (sp/await (local-leaves ys 0 (count ys) 1 split-prior leaf-prior obs-sd))))))

(let [run-case (ns-resolve 'comparison.changepoint 'run-case)
      case-data (ns-resolve 'comparison.changepoint 'case-data)
      exact (ns-resolve 'comparison.changepoint 'exact)
      summarize (ns-resolve 'comparison.changepoint 'summarize)
      model (ns-resolve 'comparison.changepoint 'model)
      decide (ns-resolve 'org.replikativ.foerster.runtime.trace 'decide-choose)
      original @decide
      [output order] *command-line-args*
      trials (if (= order "reverse")
               [[32 :leaf] [32 :tail] [128 :tail] [128 :leaf]]
               [[32 :tail] [32 :leaf] [128 :leaf] [128 :tail]])
      fixture (json/read-str (slurp "experiments/comparison/data/changepoint.json"))]
  (with-open [executor (execution/thread-pool-executor {:threads 1})]
    (run-case fixture 8 250 100 executor "split-merge" true)
    (with-redefs-fn {model local-model}
      #(run-case fixture 8 250 100 executor "split-merge" true))
    (let [rows
          (mapv (fn [[n layout]]
                  (let [observations (LongAdder.)
                        count-obs (fn [opts sp old]
                                    (when (:observed? (:savepoint/payload sp))
                                      (.increment observations))
                                    (original opts sp old))
                        hooks (cond-> {decide count-obs} (= :leaf layout) (assoc model local-model))
                        result (with-redefs-fn hooks
                                 #(run-case fixture n 500 150 executor "split-merge" false))
                        summary (summarize (apply exact (case-data fixture n))
                                           (json/read-str (json/write-str result)))
                        row (assoc summary :n n :layout layout :observations (.sum observations))]
                    (prn row)
                    (flush)
                    (assoc row :chains (:chains result))))
                trials)]
      (doseq [[_ [tail leaf]] (group-by :n rows)]
        (assert (= (:chains tail) (:chains leaf))))
      (when output
        (spit output (str (json/write-str (mapv #(dissoc % :chains) rows)) "\n"))))))
(shutdown-agents)
