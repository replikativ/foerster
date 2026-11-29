;; # Models in Worlds
;;
;; A Spindel world owns managed state and tasks. A child starts from a
;; snapshot of its parent. Writes to a managed atom in the child stay in
;; that child. Ordinary host atoms and external I/O need separate ownership.

(ns foerster.worlds
  (:require [foerster.notebook :as notebook]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.effects :refer [sample observe]]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.spindel.v2.core :as sp :refer [task]]))

;; ## Own the world, fork it, and join release
;;
;; The host binds the world when creating a managed atom or starting a
;; task. The child can use the same atom handle in its own world. Release
;; requests shutdown. Awaiting completion joins the world's work and owned
;; children. Use `finally` so cleanup runs on errors as well.

(let [parent (sp/world)]
  (try
    (let [notes (binding [sp/*world* parent] (sp/atom #{:known-fact}))
          child (sp/fork! parent)]
      (try
        (let [before (binding [sp/*world* child] @notes)
              child-notes (binding [sp/*world* child]
                            (notebook/value! (task (swap! notes conj :hypothesis))))
              parent-notes (binding [sp/*world* parent] @notes)]
          (assert (= #{:known-fact} before parent-notes))
          (assert (= #{:known-fact :hypothesis} child-notes))
          {:child-before before :child-after child-notes :parent-after parent-notes})
        (finally
          (sp/release-world! child)
          (assert (sp/await-complete child 10000 false) "Child shutdown timed out"))))
    (finally
      (sp/release-world! parent)
      (assert (sp/await-complete parent 10000 false) "Parent shutdown timed out"))))

;; ## Infer in isolated worlds
;;
;; With `:world-policy :fork`, each particle starts with the caller's managed
;; state and runs the entire model. Here the model records its hypothesis
;; before scoring it. Each result contains the original fact and only that
;; particle's hypothesis.

(defn hypothesis [notes]
  (task
   (let [cause (sample (dist/categorical {:rain 0.3 :sprinkler 0.7}) :id :cause)]
     (swap! notes conj cause)
     (observe (dist/flip (if (= cause :rain) 0.9 0.4)) true :id :wet-grass)
     {:cause cause :notes @notes})))

(notebook/run!
 (fn []
   (let [notes (sp/atom #{:known-fact})
         posterior (notebook/value!
                    (infer/smc-infer (fn [] (hypothesis notes)) 500
                                     {:world-policy :fork :seed 3}))
         particles (mapv m/get-value (m/get-contexts posterior))
         p-rain (:mean (infer/query posterior #(if (= :rain (:cause %)) 1.0 0.0)))
         exact (/ 0.27 (+ 0.27 0.28))]
     (assert (= 500 (count particles)))
     (assert (= #{:known-fact} @notes))
     (assert (every? (fn [{:keys [cause notes]}] (= #{:known-fact cause} notes)) particles))
     (assert (< (Math/abs (- p-rain exact)) 0.08) "SMC disagrees with Bayes' rule")
     (task {:particle-histories (frequencies (map :notes particles))
            :caller-notes @notes
            :estimated-p-rain p-rain
            :exact-p-rain exact}))))

;; Keep speculative updates in managed state. A fork does not give a
;; particle a budget or authority over external services. See the
;; [worlds guide](https://github.com/replikativ/foerster/blob/main/doc/worlds.md)
;; for world policies, and [Inference in a Running Application](foerster.queue.html)
;; for a scheduler checked against exact enumeration.
