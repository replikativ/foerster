(ns org.replikativ.foerster.trampoline-test
  (:require #?(:clj [clojure.test :refer [deftest is]]
               :cljs [cljs.test :refer-macros [deftest is]])
            [is.simm.partial-cps.async :as pcps #?@(:cljs [:include-macros true])]
            [is.simm.partial-cps.runtime :as runtime]
            [org.replikativ.foerster.population.path :as path]
            [org.replikativ.foerster.runtime.execution :as execution]
            [org.replikativ.foerster.runtime.lifetime :as lt]
            [org.replikativ.spindel.core :as sp]))

(defn- repeat-op [make-op]
  (pcps/async
   (loop [i 0]
     (if (< i 3000)
       (do (pcps/await (make-op)) (recur (inc i)))
       i))))

(deftest inline-parallel-resumes-the-parent-on-its-trampoline
  (doseq [drop? [false true]]
    (let [parallel (execution/parallel nil 1
                                       (fn [i resolve _]
                                         (let [result (resolve i)]
                                           (when-not drop? result))))]
      (is (= 3000 (path/run-sync (repeat-op (constantly parallel))))))))

(deftest branch-failure-before-settlement-stops-launch
  (let [error (ex-info "failed branch" {})
        started (atom [])
        op (execution/parallel nil 3
                               (fn [i resolve _]
                                 (swap! started conj i)
                                 (if (zero? i)
                                   (runtime/->thunk #(throw error))
                                   (resolve i))))
        result (atom [])]
    (pcps/with-trampoline
      (op #(swap! result conj [:ok %]) #(swap! result conj [:error %])))
    (is (= [0] @started))
    (is (= [[:error error]] @result))))

(defn- cancel-while-admitted [resolve reject]
  (let [l (lt/create)]
    (lt/with-admission (lt/with {} l)
      (fn []
        (lt/cancel! l)
        ;; The last admission leaving delivers this waiter inline.
        ((lt/finish-op l) resolve reject)))))

(deftest inline-cancellation-drains-each-lifetime
  (is (= 3000 (path/run-sync (repeat-op (constantly cancel-while-admitted))))))

(deftest empty-worlds-join-without-nesting-trampolines
  (is (= 3000 (path/run-sync (repeat-op #(lt/release-op (sp/world)))))))

(deftest synchronous-backend-finishes-inside-an-enclosing-trampoline
  (let [op (execution/parallel nil 1 (fn [i resolve _] (resolve i)))]
    (pcps/with-trampoline
      (is (= 3000 (path/run-sync (repeat-op (constantly op))))))))

(deftest inline-parallel-can-recover-and-recur
  (let [error (ex-info "retry" {})
        op (execution/parallel nil 1 (fn [_ _ reject] (reject error)))
        run (pcps/async
             (loop [i 0]
               (if (< i 3000)
                 (let [caught (try (pcps/await op)
                                   (catch #?(:clj Throwable :cljs :default) e e))]
                   (if (identical? error caught) (recur (inc i)) :wrong-error))
                 i)))]
    (is (= 3000 (path/run-sync run)))))
