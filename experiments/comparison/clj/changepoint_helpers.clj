(ns comparison.changepoint-helpers
  (:require [org.replikativ.foerster.analysis :as analysis]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.effects :refer [observe sample]]
            [org.replikativ.spindel.core :as sp]))

(declare segments)

(def segments
  (analysis/model [lo hi node split-prior leaf-prior]
                  (if (and (> (- hi lo) 1) (sample split-prior :id [:split node]))
                    (let [mid (quot (+ lo hi) 2)
                          left (sp/await (segments lo mid (* 2 node) split-prior leaf-prior))
                          right (sp/await (segments mid hi (inc (* 2 node)) split-prior leaf-prior))]
                      (into left right))
                    [[lo hi (sample leaf-prior :id [:mean node])]])))

(def score-leaf
  (analysis/model [lo hi mean ys obs-sd]
                  (let [likelihood (dist/normal mean obs-sd)]
                    (doseq [i (range lo hi)]
                      (observe likelihood (nth ys i) :id [:y i])))))
