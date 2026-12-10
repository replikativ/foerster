(ns comparison.changepoint-choices
  (:require [clojure.data.json :as json]
            [org.replikativ.foerster.analysis :as analysis]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.effects :refer [observe sample]]
            [org.replikativ.foerster.runtime.execution :as execution]
            [org.replikativ.foerster.runtime.trace :as trace]
            [org.replikativ.spindel.core :as sp :refer [task]]))

(load-file "experiments/comparison/clj/changepoint.clj")

(def ^:private verified-model
  (analysis/model [ys p leaf-sd obs-sd]
                  (let [split-prior (dist/flip p)
                        leaf-prior (dist/normal 0.0 leaf-sd)]
                    (letfn [(segments [lo hi node]
                              (task
                               (if (if (> (- hi lo) 1)
                                     (sample split-prior :id [:split node])
                                     false)
                                 (let [mid (quot (+ lo hi) 2)
                                       left (sp/await (segments lo mid (* 2 node)))
                                       right (sp/await (segments mid hi (inc (* 2 node))))]
                                   (into left right))
                                 [[lo hi (sample leaf-prior :id [:mean node])]])))]
                      (let [leaves (sp/await (segments 0 (count ys) 1))]
                        (loop [leaf-index 0]
                          (if (< leaf-index (count leaves))
                            (let [leaf (nth leaves leaf-index)
                                  law (dist/normal (nth leaf 2) obs-sd)
                                  end (nth leaf 1)]
                              (loop [i (nth leaf 0)]
                                (if (< i end)
                                  (do (observe law (nth ys i) :id [:y i])
                                      (recur (inc i)))
                                  nil))
                              (recur (inc leaf-index)))
                            nil))
                        (dec (count leaves)))))))

(defn- run-integrated! [output fixture run model-var opts size draws burn]
  (with-open [executor (execution/thread-pool-executor {:threads 1})]
    (letfn [(trial [size draws burn mode]
              (with-redefs-fn (cond-> {model-var verified-model}
                                (= mode :world) (assoc #'trace/local-replay (constantly nil)))
                #(run fixture size draws burn executor "split-merge" false opts)))]
      (let [local trace/local-replay
            proposals (atom 0)]
        (with-redefs [trace/local-replay (fn [& args]
                                           (when-let [candidate (apply local args)]
                                             (swap! proposals inc)
                                             candidate))]
          (trial 8 40 20 :local))
        (assert (= 240 @proposals) "Expected the public kernel to evaluate every proposal locally"))
      (doseq [mode [:local :world]] (trial 32 1000 500 mode))
      (let [rows (mapv (fn [mode]
                         (let [row (assoc (trial size draws burn mode)
                                          :mode mode :attempts (* 4 (+ draws burn)))]
                           (prn (dissoc row :chains))
                           (flush)
                           row))
                       [:world :local :local :world :world :local :local :world])]
        (doseq [mode [:local :world]]
          (assert (apply = (map :chains (filter #(= mode (:mode %)) rows)))))
        (spit output (str (json/write-str rows) "\n"))))))

(defn -main [output & [size draws burn]]
  (try
    (run-integrated! output (json/read-str (slurp "experiments/comparison/data/changepoint.json"))
                     (ns-resolve 'comparison.changepoint 'run-case)
                     (ns-resolve 'comparison.changepoint 'model)
                     {:inline-observations? true}
                     (parse-long (or size "128"))
                     (parse-long (or draws "1500"))
                     (parse-long (or burn "500")))
    (finally (shutdown-agents))))
