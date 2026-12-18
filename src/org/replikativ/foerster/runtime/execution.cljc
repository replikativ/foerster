(ns org.replikativ.foerster.runtime.execution
  "Shared execution of independent CPS operations. Fail-fast rejection does
  not cancel/join children; their owning inference scope supplies that lifetime."
  (:require [is.simm.partial-cps.async :as pcps]
            [is.simm.partial-cps.runtime :as cps-runtime]
            [org.replikativ.spindel.host :as hs]))

(def ^:private inline-executor
  #?(:clj (reify java.util.concurrent.Executor
            (execute [_ r] (.run ^Runnable r)))
     :cljs nil))

(defn synchronous-executor
  "Runs each submitted inference operation on the calling thread on the JVM.
  World drainers that need to hand off run on Spindel's host executor."
  []
  inline-executor)

(defn world-executor
  "The asynchronous executor for handoffs between world turns (Spindel H2).
  An inference driver can run its own submissions inline."
  [executor]
  (if (identical? executor inline-executor) (hs/executor) executor))

(defn thread-pool-executor
  "A fixed pool of `:threads` threads (JVM)."
  [{:keys [threads] :or {threads 2}}]
  #?(:clj (java.util.concurrent.Executors/newFixedThreadPool (int threads))
     :cljs nil))

(defn spread!
  "Runs `(f i)` for i below `n`, over the threads of `executor` (spindel's
  default executor when nil) on the JVM; one after another in ClojureScript.
  Each particle is a world of its own, so its resume runs on whichever thread
  takes it (spindel: one slice at a time per world, parallel across worlds)."
  [executor n f]
  #?(:clj (let [^java.util.concurrent.Executor e (or executor (hs/executor))]
            (dotimes [i n] (.execute e ^Runnable (fn [] (f i)))))
     :cljs (dotimes [i n] (f i))))

(defn parallel
  "Run (start i resolve reject), preserving index order. Reject on first error,
  including a synchronous start exception; skip work not started after failure.
  executor is optional. An owner must cancel/join any already-started children."
  [executor n start]
  (when-not (nat-int? n)
    (throw (ex-info "Operation count must be nonnegative" {:type ::invalid-count :count n})))
  (fn [resolve reject]
    (if (zero? n)
      (resolve [])
      (let [out (object-array n)
            remaining (atom n)
            failed? (atom false)
            ;; The branch loop below owns only branch work. Hand the
            ;; parent's next bounce to partial-cps and keep it out of
            ;; that loop, even if start returns the callback's result.
            deliver! (fn [callback value]
                       (pcps/invoke-continuation callback value)
                       nil)
            launch (fn [i]
                     (when-not @failed?
                       (let [settled? (atom false)
                             accept (fn [v]
                                      (when (compare-and-set! settled? false true)
                                        (aset out i v)
                                        (when (and (zero? (swap! remaining dec)) (not @failed?))
                                          (deliver! resolve (vec out)))))
                             fail (fn [e]
                                    (when (and (compare-and-set! settled? false true)
                                               (compare-and-set! failed? false true))
                                      (deliver! reject e)))]
                         (try
                           ;; A branch may return a Thunk under an enclosing
                           ;; trampoline; drive it to its first real suspension.
                           (loop [result (start i accept fail)]
                             (when (cps-runtime/thunk? result)
                               (recur (cps-runtime/force-thunk result))))
                           (catch #?(:clj Throwable :cljs :default) e (fail e))))))]
        (if executor (spread! executor n launch)
            (dotimes [i n] (launch i)))))))
