(ns org.replikativ.foerster.terminal-compiler
  "JVM lowering of terminal model regions. Binding identities, macro expansion
  and host calls come from tools.analyzer. Beichte certifies the lowered AST."
  (:require [beichte.analyze :as effects-analysis]
            [beichte.core :as beichte]
            [clojure.tools.analyzer :as analyzer]
            [clojure.tools.analyzer.ast :as ast]
            [clojure.tools.analyzer.jvm :as jvm]
            [clojure.tools.analyzer.passes.jvm.emit-form :as emit]
            [org.replikativ.foerster.analysis :as analysis]
            [org.replikativ.foerster.choice-compiler :as sites]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.effects :as effects]
            [org.replikativ.foerster.runtime.region :as region]
            [org.replikativ.spindel.compiler :as compiler]
            [org.replikativ.spindel.core :as sp]
            [org.replikativ.spindel.impl.engine :as engine])
  (:import [clojure.lang Var]))

(defn ^:no-doc task-expression [_]
  (throw (IllegalStateException. "A compiler marker escaped terminal lowering")))

(def ^:dynamic *reuse-subcalls* true)

(defn- refuse! [form]
  (throw (ex-info "Unsupported terminal compilation" {:type ::unsupported :form form})))

(defn- resolved [env s]
  (when (and (symbol? s) (not (contains? (:locals env) s)))
    (ns-resolve (:ns env) s)))

(defn- expand [form env]
  (let [v (when (seq? form) (resolved env (first form)))]
    (cond
      (or (= v #'sp/task) (= v #'org.replikativ.spindel.impl.engine/task))
      (with-meta `(task-expression (fn [] ~@(rest form))) (meta form))

      ;; Expanding a user macro a second time can have compile-time effects.
      (and (:macro (meta v)) (not= 'clojure.core (ns-name (:ns (meta v)))))
      (refuse! form)

      :else (jvm/macroexpand-1 form env))))

(def ^:private invokes #{:invoke :prim-invoke})
(defn- invocation-var [node]
  (when (invokes (:op node)) (get-in node [:fn :var])))

(defn- only-result [body]
  (if (and (= :do (:op body)) (empty? (:statements body))) (:ret body) body))

(defn- task-body [method]
  (let [body (only-result (:body method))]
    (when (= #'task-expression (invocation-var body))
      (let [[f] (:args body)]
        (when (and (= :fn (:op f)) (= 1 (count (:methods f)))
                   (empty? (:params (first (:methods f)))))
          (:body (first (:methods f))))))))

(defn- task-functions [tree]
  (into #{}
        (mapcat (fn [{:keys [bindings]}]
                  (mapcat (fn [{:keys [name init]}]
                            (when (and (= :fn (:op init))
                                       (every? task-body (:methods init)))
                              (filter some? [name (get-in init [:local :name])])))
                          bindings)))
        (filter #(= :letfn (:op %)) (ast/nodes tree))))

(defn- awaited-invocation [node]
  (when (and (#{#'sp/await #'org.replikativ.spindel.impl.engine/await} (invocation-var node))
             (= 1 (count (:args node))))
    (let [arg (first (:args node))]
      (when (invokes (:op arg))
        arg))))

(defn- awaited-call [tasks node]
  (when-let [call (awaited-invocation node)]
    (when (and (= :local (get-in call [:fn :op])) (contains? tasks (get-in call [:fn :name])))
      call)))

(defn- fuse-awaited-tasks [tree]
  (let [tasks (task-functions tree)
        nodes (ast/nodes tree)
        uses (frequencies (keep #(when (and (= :local (:op %)) (contains? tasks (:name %))) (:name %)) nodes))
        awaited (frequencies (keep #(get-in (awaited-call tasks %) [:fn :name]) nodes))]
    (when-not (= uses awaited) (refuse! (:form tree)))
    (ast/postwalk
     tree (fn [node]
            (or (awaited-call tasks node)
                (when (and (= :binding (:op node)) (= :letfn (:local node))
                           (contains? tasks (:name node)))
                  (update-in node [:init :methods]
                             #(mapv (fn [method]
                                      (assoc method :body (task-body method) ::fused-task (gensym "task"))) %)))
                node)))))

(defn- qualified [^Var v]
  (symbol (str (ns-name (.ns v))) (name (.sym v))))

(defn- effect-kind [v]
  (when (and v (#{"org.replikativ.foerster.effects" "org.replikativ.foerster.core"} (namespace (qualified v))))
    (case (name (qualified v))
      "sample" :sample
      "observe" :observe
      nil)))

;; Collection conversion can read *print-length* and other task bindings.
;; Detached replay does not restore them. Preserve Beichte's purity judgment
;; while excluding these calls from regions that require only choice effects.
(def ^:private binding-sensitive {:effect :pure :flags #{::binding-sensitive}})

(def ^:private runtime-registry
  (beichte/extend-registry
   (beichte/default-registry)
   {#'str binding-sensitive
    ["java.lang.String" 'valueOf] binding-sensitive
    #'dist/binomial :pure #'dist/normal :pure #'dist/flip :pure #'dist/bernoulli :pure #'dist/discrete :pure
    ;; Class loading depends on the world turn's thread context and can run an initializer.
    ["clojure.lang.RT" 'classForName] :io
    ["clojure.lang.RT" 'classForNameNonLoading] :io
    ["java.lang.Class" 'forName] :io
    ;; The normalized iteration uses these on chunks generated from the
    ;; region's checked inputs. No custom or lazy captured sequence is admitted.
    #'chunked-seq? :pure #'chunk-first :pure #'chunk-rest :pure}))

(def ^:private linked-runtime
  ;; Link the declared runtime once. Individual programs retain only their
  ;; resolved targets and check them at entry and replay.
  (into {} (keep (fn [[entry _]]
                   (when (and (var? entry) (not (.isDynamic ^Var entry)) (bound? entry))
                     [entry (.getRawRoot ^Var entry)])))
        runtime-registry))

(defn ^:no-doc links [vars]
  (mapv linked-runtime vars))

(defn ^:no-doc linked? [vars values]
  (let [n (count vars)]
    (loop [i 0]
      (or (= i n)
          (let [expected (nth values i)]
            (and (some? expected) (identical? expected @(nth vars i)) (recur (inc i))))))))

(defn ^:no-doc linked-effects? [effects]
  (every? (fn [sym]
            (identical? (get effects/handlers (symbol (name sym)))
                        (engine/registered-effect-handler sym)))
          effects))

(def ^:private runtime-calls
  #{:invoke :prim-invoke :static-call :instance-call})

(def ^:private structural-ops
  #{:fn :fn-method :binding :local :letfn :let :loop :recur :if :do :const :var
    :map :set :vector :quote :with-meta :case :case-test :case-then})

(defn- const-node [v]
  {:op :const :val v :form v :children []})

(defn- local-node [s]
  {:op :local :name s :form s :children []})

(defn- analyze-in [ns-name form]
  (jvm/analyze form (assoc (jvm/empty-env) :ns ns-name)
               {:bindings {#'analyzer/macroexpand-1 expand}}))

(defn- prepare-definition [ns params forms]
  (try
    (emit/emit-form (analyze-in (ns-name ns) (list* 'fn params forms)) #{:hygienic :qualified-symbols})
    (catch Exception _ nil)))

(defn- linked-definition [^Var v]
  (when (and v (.hasRoot v) (not (.isDynamic v)))
    (analysis/model-definition (.getRawRoot v))))

(defn ^:no-doc model-links [vars definitions]
  (mapv (fn [v id]
          (let [f @v]
            (when (= id (:id (analysis/model-definition f))) f)))
        vars definitions))

(defn- model-graph [root]
  (loop [pending [root], models {}]
    (if-let [tree (peek pending)]
      (let [new-models (into {}
                             (keep (fn [v]
                                     (when-let [{:keys [id ns form]} (linked-definition v)]
                                       [v {:id id :name (gensym "model")
                                           :tree (ast/postwalk (fuse-awaited-tasks (analyze-in ns form))
                                                               #(if (effect-kind (invocation-var %))
                                                                  (assoc % ::source-ns ns) %))}])))
                             (into #{} (comp (keep awaited-invocation) (keep invocation-var) (remove models)) (ast/nodes tree)))]
        (recur (into (pop pending) (map :tree) (vals new-models)) (into models new-models)))
      models)))

(defn- lower-model-calls [models tree]
  (let [nodes (ast/nodes tree)
        calls (frequencies (keep #(let [v (some-> % awaited-invocation invocation-var)] (when (contains? models v) v)) nodes))
        uses (frequencies (keep #(when (and (= :var (:op %)) (contains? models (:var %))) (:var %)) nodes))]
    (when-not (= calls uses) (refuse! (:form tree)))
    (ast/postwalk tree
                  (fn [node]
                    (if-let [name (some-> node awaited-invocation invocation-var models :name)]
                      (assoc (awaited-invocation node) :op :invoke :fn (assoc (local-node name) :local :letfn))
                      node)))))

(defn- import-models [tree models]
  (if (empty? models)
    tree
    (let [tree (lower-model-calls models tree)
          bindings (mapv (fn [{:keys [name tree]}]
                           {:op :binding :name name
                            :init (-> (lower-model-calls models tree)
                                      (update :methods #(mapv (fn [method]
                                                                (assoc method ::fused-task (gensym "model-task"))) %)))
                            :children [:init]})
                         (vals models))]
      (update-in tree [:methods 0 :body]
                 (fn [body] {:op :letfn :bindings bindings :body body :children [:bindings :body]})))))

(defn- vector-node [items]
  {:op :vector :items (vec items) :children [:items]})

(def ^:private repeatable-reads
  #{#'seq #'first #'next #'range #'chunked-seq? #'chunk-first #'chunk-rest
    #'dist/binomial #'dist/normal #'dist/flip #'dist/bernoulli #'dist/discrete})

(defn- repeatable-node? [{:keys [op class method var val] :as node}]
  ;; Memoizing a helper needs value determinism as well as Beichte purity.
  ;; Check its own body and decline indirect calls and calls to other helpers.
  (case op
    (:invoke :prim-invoke) (let [v (invocation-var node)]
                             (or (= :observe (effect-kind v)) (contains? repeatable-reads v)))
    :var (or (= :observe (effect-kind var)) (contains? repeatable-reads var))
    :static-call (or (contains? #{clojure.lang.Numbers Math StrictMath} class)
                     (and (= clojure.lang.RT class) (contains? '#{nth count intCast longCast doubleCast} method)))
    :instance-call (and (= clojure.lang.Indexed class) (= 'nth method))
    :const (region/inert? val)
    (contains? #{:binding :local :let :loop :recur :if :do :vector} op)))

(defn- observation-call [method]
  (when (::fused-task method)
    (let [nodes (ast/nodes (:body method))
          effects (into #{} (keep #(effect-kind (invocation-var %))) nodes)]
      (when (and (= #{:observe} effects)
                 (every? repeatable-node? nodes)
                 (not-any? #(and (= :recur (:op %)) (= (:loop-id method) (:loop-id %))) nodes))
        (let [args (mapv :name (:params method))
              bound (into (set args) (keep #(when (= :binding (:op %)) (:name %))) nodes)
              captures (distinct (keep #(when (and (= :local (:op %)) (not (bound (:name %))))
                                          (:name %))
                                       nodes))]
          [args captures])))))

(defn- wrap-observations [method memo id args captures]
  (let [run {:op :fn
             :methods [{:op :fn-method :params [] :body (:body method) :children [:body]}]
             :children [:methods]}]
    (assoc method :body {:op :invoke :fn (local-node memo)
                         :args [(const-node id) (vector-node (map local-node args))
                                (vector-node (map local-node captures)) run]
                         :children [:fn :args]})))

(defn- lower-choice [ns-name emitter node]
  (let [v (invocation-var node)
        kind (effect-kind v)
        observed? (= :observe kind)
        args (:args node)
        start (if observed? 2 1)
        options (subvec args (min start (count args)))
        ks (take-nth 2 options)
        pairs (into {} (map (fn [[k v]] [(:val k) v])) (partition 2 options))]
    (when-not (and (<= start (count args)) (even? (count options))
                   (every? #(and (= :const (:op %)) (#{:id :init} (:val %))) ks)
                   (= (count ks) (count pairs))
                   (contains? pairs :id)
                   (or (not observed?) (not (contains? pairs :init))))
      (refuse! (:form node)))
    (let [law (first args)
          init (get pairs :init (const-node nil))
          decide (fn [law init]
                   (assoc node :op :invoke :fn (local-node emitter)
                          :args [(const-node (compiler/site-id (or (::source-ns node) ns-name) (:form node)))
                                 (const-node observed?) law
                                 (if observed? (nth args 1) (const-node nil))
                                 (:id pairs) init]
                          :children [:fn :args]))]
      (if (= :init (:val (first ks)))
        (let [law-name (gensym "law")
              init-name (gensym "init")]
          {:op :let
           :bindings [{:name law-name :init law} {:name init-name :init init}]
           :body (decide (local-node law-name) (local-node init-name))
           :children [:bindings :body]})
        (decide law init)))))

(defn- compile-body [ns inputs forms]
  (let [record (gensym "decision")
        memo (gensym "memo")
        tree (fuse-awaited-tasks (analyze-in (ns-name ns) (list* 'fn (into [record memo] inputs) forms)))
        models (model-graph tree)
        tree (import-models tree models)
        nodes (ast/nodes tree)
        site-uses (frequencies (keep #(let [v (invocation-var %)] (when (effect-kind v) v)) nodes))
        site-vars (set (keys site-uses))
        references (keep #(when (= :var (:op %)) (:var %)) nodes)
        targets (vec (distinct (remove site-vars references)))
        params (:params (first (:methods tree)))
        [record memo] (map :name (take 2 params))
        used (into #{} (keep #(when (= :local (:op %)) (:name %))) nodes)
        captures (into [] (filter #(contains? used (:name %))) (drop 2 params))
        bindings (zipmap targets (repeatedly #(gensym "linked")))
        registry (beichte/extend-registry runtime-registry
                                          (zipmap site-vars (repeat {:effect :pure :flags #{::choice}})))
        analysis (beichte/make-context {:registry registry :source-resolver nil})]
    (when (and (some #(= :sample (effect-kind %)) site-vars)
               (= site-uses (frequencies (filter site-vars references)))
               (every? linked-runtime targets)
               (every? #(or (structural-ops (:op %)) (runtime-calls (:op %))) nodes)
               (= {:effect :pure :flags #{::choice}}
                  (effects-analysis/infer-descriptor analysis tree)))
      (let [calls (when *reuse-subcalls*
                    (into {} (keep (fn [node]
                                     (when-let [call (observation-call node)]
                                       [(::fused-task node) call])))
                          nodes))
            tree (assoc-in tree [:methods 0 :params] (into (vec (take 2 params)) captures))
            tree (ast/postwalk tree
                               (fn [n]
                                 (cond
                                   (effect-kind (invocation-var n)) (lower-choice (ns-name ns) record n)
                                   (::fused-task n) (if-let [[args captures] (get calls (::fused-task n))]
                                                      (wrap-observations n memo (keyword (name (::fused-task n))) args captures)
                                                      n)
                                   (and (= :var (:op n)) (contains? bindings (:var n)))
                                   (local-node (bindings (:var n)))
                                   :else n)))]
        {:captures (mapv :form captures)
         :reuse? (boolean (seq calls))
         :sites (mapv qualified site-vars)
         :models (mapv (fn [[v {:keys [id]}]] [(qualified v) id]) models)
         :targets (mapv qualified targets)
         :bindings (mapv bindings targets)
         :native (emit/emit-form tree #{:hygienic :qualified-symbols})}))))

(defn- try-compile [ns inputs forms]
  (try (compile-body ns inputs forms)
       (catch Exception _ nil)))

(defn- emit-region [token fallback {:keys [captures sites targets models bindings native reuse?]}]
  (let [values (gensym "links")
        helper-vars (gensym "helper-vars")
        helpers (gensym "helpers")
        begin (with-meta `(region/begin ~token) {::compiler/site-salt ::begin})
        ready (gensym "ready")
        run (with-meta
              `(region/run-region
                (let [~@(mapcat (fn [i binding] [binding `(nth ~values ~i)]) (range) bindings)
                      native# ~native]
                  (fn [decide# memo#] (native# decide# memo# ~@captures)))
                ~ready (engine/isolated-task-turn?) ~reuse?)
              {::compiler/site-salt ::run})]
    `(let [result# (when (and (engine/isolated-task-turn?) (region/eligible? ~token [~@captures]))
                     (let [vars# [~@(map #(list 'var %) targets)]
                           ~values (links vars#)
                           ~@(when (seq models)
                               [helper-vars (mapv #(list 'var (first %)) models)
                                helpers `(model-links ~helper-vars '~(mapv second models))])
                           ~ready (fn [] (and (linked? vars# ~values) (linked-effects? '~sites)
                                              ~@(when (seq models)
                                                  [`(nil? analysis/*probe*) `(linked? ~helper-vars ~helpers)])))]
                       (when (~ready)
                         ~begin
                         ~run)))]
       (if result# (nth result# 0) (do ~@fallback)))))

(defn compile-tail
  "Try a terminal suffix of a model body, keeping the prefix in its task."
  [ns inputs forms token]
  (let [inputs (vec (distinct (filter simple-symbol? inputs)))]
    (when (seq forms)
      (if-let [proof (try-compile ns inputs forms)]
        [(emit-region token forms proof)]
        (if (next forms)
          (when-let [tail (compile-tail ns inputs (next forms) token)]
            (cons (first forms) tail))
          (let [[head bindings & body] (when (seq? (first forms)) (first forms))]
            (when (and (symbol? head) (not (some #{head} inputs))
                       (identical? #'clojure.core/let (ns-resolve ns head))
                       (vector? bindings) (seq bindings)
                       (simple-symbol? (first bindings)))
              (let [[name value & rest] bindings
                    nested (if (seq rest) [(list* head (vec rest) body)] body)]
                (when-let [tail (compile-tail ns (conj inputs name) nested token)]
                  [(list* head [name value] tail)])))))))))

(defn install!
  "Install choice preparation and terminal lowering before compiling models."
  []
  (sites/install!)
  (analysis/register-terminal-compiler! (with-meta compile-tail {::analysis/prepare-definition prepare-definition})))
