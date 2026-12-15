;; Run in a fresh JVM with clojure -M:effect-compiler experiments/compiler_audit.clj
;; Instrumentation temporarily replaces Vars. Terminal lowering is installed last.
(ns compiler-audit
  (:require [org.replikativ.foerster.analysis :as a]
            [org.replikativ.foerster.analysis.dag :as dag]
            [org.replikativ.foerster.analysis.ir :as ir]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.effects :refer [sample observe]]
            [org.replikativ.foerster.inference.planning :as p]
            [org.replikativ.foerster.inference.compiled :as c]
            [org.replikativ.spindel.compiler :as sc]
            [org.replikativ.spindel.core :as sp]
            [org.replikativ.foerster.terminal-compiler :as tc]))

(defn measured [label f]
  (let [counts (atom {})
        instrument (fn [v]
                     (let [orig @v]
                       [v (fn [& xs]
                            (swap! counts update (:name (meta v)) (fnil inc 0))
                            (apply orig xs))]))
        hooks [#'ir/resolve-form #'a/analyze-form #'a/walk #'sc/prepare-effect
               #'tc/analyze-in #'c/refusals #'c/emit-graph #'clojure.core/eval]
        result (with-redefs-fn (into {} (map instrument hooks)) f)]
    (prn label @counts)
    result))

;; Unlike separate calls to explain and plan, materialization can share
;; the chosen graph. The score loop should not reach any hook.
(def form '(a/model [y] (let [x (sample (d/normal 0.0 1.0) :id :x)]
                          (observe (d/normal x 1.0) y :id :y) x)))
(def model (measured :definition #(eval form)))
(def app (a/application model 1.0))
(measured :explain #(infer/explain-inference app {:method :rmh}))
(def plan (measured :plan #(p/plan app :rmh {})))
(prn :backend (:backend plan))
(def executable (measured :materialize #(p/materialize plan)))
(measured :score-100 #(dotimes [_ 100] ((:log-density executable) (double-array [0.0]))))

;; Compare underlying task expansion with the additional Foerster walk.
(def expansions (atom 0))
(defmacro counted [x] (swap! expansions inc) x)
(def plain (fn [] (sp/task (let [x (sample (d/normal 0.0 1.0) :id :x)] (counted x)))))
(prn :plain-task-expansions @expansions)
(reset! expansions 0)
(def macro-model (a/model [] (let [x (sample (d/normal 0.0 1.0) :id :x)] (counted x))))
(prn :macro-expansions @expansions)

;; A known name is insufficient evidence about a current implementation.
(def constant-model (a/model [] (let [x (sample (d/normal (d/lgamma 2.0) 1.0) :id :x)] x)))
(let [calls (atom 0) orig d/lgamma
      decision (with-redefs [d/lgamma (fn [x] (swap! calls inc) (orig x))]
                 (infer/explain-inference (a/application constant-model) {:method :rmh}))]
  (prn :explain-rebound-lgamma @calls (:backend decision)))

;; Identity, not structural equality, distinguishes a shared expression
;; from two independent computations that happen to look alike.
(defn distinct-additions [e]
  (let [seen (java.util.IdentityHashMap.)]
    (letfn [(visit [node]
              (when (and (seq? node) (= 'clojure.core/+ (first node))
                         (nil? (.put seen node true)))
                (doseq [arg (rest node)] (visit arg))))]
      (visit e)
      (.size seen))))

(doseq [n [2 4 8 12 32 128]]
  (let [sym #(symbol (str "v" %))
        bindings (into '[v0 (sample (d/normal 0.0 1.0) :id :x)]
                       (mapcat (fn [i] [(sym i) (list '+ (sym (dec i)) (sym (dec i)))]) (range 1 (inc n))))
        body (list 'let bindings (sym n))
        task-form (list 'fn [] (list 'sp/task body))
        model-form (list 'a/model [] body)
        g (a/analyze-form body {:ns *ns*})
        e (get-in g [:result :expr])
        compile-status (fn [form]
                         (try (eval form) :ok
                              (catch clojure.lang.Compiler$CompilerException err
                                (let [root (last (take-while some? (iterate ex-cause err)))]
                                  (if (= "Method code too large!" (ex-message root))
                                    :too-large (throw err))))))]
    (prn :bindings n :shared-nodes (distinct-additions e)
         :expanded-adds (dec (reduce *' 1 (repeat n 2)))
         :emitted-adds (count (filter #{'clojure.core/+} (tree-seq coll? seq (dag/code e identity))))
         :task (compile-status task-form) :model (compile-status model-form)
         :model-without-graph (with-redefs [a/analyze-form (constantly {})] (compile-status model-form)))))

;; Count graph visits independently of runtime scores. Only the counter is
;; static here. The running sum depends on both latent values.
(def recurrence
  (a/model [ys]
           (let [x (sample (d/normal 0.0 1.0) :id :x)
                 u (+ x x)
                 z (sample (d/normal u 1.0) :id :z)
                 v (if (pos? z) (+ u z) (- u z))]
             (loop [i 0 s v]
               (if (< i (count ys))
                 (do (observe (d/normal s 1.0) (nth ys i) :id [:y i])
                     (recur (inc i) (+ s x)))
                 [x z s])))))

(defn check-recurrence [n]
  (let [ys (vec (repeat n 0.5))
        walk a/walk
        visits (volatile! 0)
        graph (with-redefs [a/walk (fn [st op]
                                     (when (= :site (first op)) (vswap! visits inc))
                                     (walk st op))]
                (c/automatic-graph recurrence [ys]))
        ^com.sun.management.ThreadMXBean bean (java.lang.management.ManagementFactory/getThreadMXBean)
        start (.getCurrentThreadAllocatedBytes bean)
        reasons (c/refusals graph)
        bytes (- (.getCurrentThreadAllocatedBytes bean) start)]
    (prn :observations n :site-visits @visits :validation-bytes bytes
         :refusal (first reasons))))

(doseq [n [32 128 256 512 1000]] (check-recurrence n))

(tc/install!)
(measured :definition-with-terminal #(eval form))
(shutdown-agents)
