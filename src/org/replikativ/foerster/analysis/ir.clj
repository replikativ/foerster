(ns org.replikativ.foerster.analysis.ir
  "Definition-local, structured operations [op data operands]. Operands are
  ordered. Branch arms and loop bodies are nested blocks, never eager inputs.
  Local references name an integer binding, parameters retain their symbols.
  Keep source forms only for diagnostics and public graph annotations."
  (:require [org.replikativ.foerster.analysis.fold :as fold]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.spindel.impl.cps :as cps]))

(def ^:private site-fns
  '{org.replikativ.foerster.effects/sample :choose
    org.replikativ.foerster.core/sample :choose
    org.replikativ.foerster.effects/observe :observed
    org.replikativ.foerster.core/observe :observed
    org.replikativ.foerster.effects/choose :choose
    org.replikativ.foerster.effects/factor :factor
    org.replikativ.foerster.core/factor :factor})

(def ^:private spin-macros
  '#{org.replikativ.spindel.core/task org.replikativ.spindel.core/spin
     org.replikativ.spindel.impl.engine/task org.replikativ.spindel.impl.engine/spin})

(def ^:private trusted-macros
  '#{clojure.core/let clojure.core/loop clojure.core/when
     clojure.core/when-not clojure.core/if-not})

(def ^:private graph-macros
  ;; These framework wrappers expand without the caller's lexical
  ;; environment. Inspect their bodies for dependencies only. They remain
  ;; boundaries for static execution, including the effects they introduce.
  '#{org.replikativ.spindel.core/with-path
     org.replikativ.spindel.impl.engine/with-path
     org.replikativ.foerster.runtime.async/await-op
     org.replikativ.foerster.tracked/tracked
     org.replikativ.foerster.tracked/tracked-with
     org.replikativ.foerster.tracked/frame-body
     org.replikativ.foerster.tracked/keyed})

(defn- target [ns env f]
  (when (and (symbol? f) (not (contains? env f)))
    (let [v (try (ns-resolve ns f) (catch Exception _ nil))]
      (when (var? v) v))))

(defn- qualified [^clojure.lang.Var v]
  (when v (symbol (str (.-ns v)) (str (.-sym v)))))

(defn- site
  "Resolve the law and argument positions once. The argument vector
  preserves source order, including choose's optional observed value."
  [ns kind form resolve-arg]
  (let [[_ law & more] form
        {:keys [line column]} (meta form)
        dist (resolve-arg law)
        ctor (when (and (not= :factor kind) (= :constructor (first dist)))
               (symbol (name (second dist))))
        options (if (= kind :observed) (rest more) more)
        ks (take-nth 2 options)
        allowed (if (= kind :choose) #{:id :observe} #{:id})
        valid? (and (next form) (or (not= kind :observed) (seq more))
                    (even? (count options)) (= (count ks) (count (set ks))) (every? allowed ks))
        pairs (partition 2 options)
        args (cond->> pairs (= kind :observed) (cons [:observe (first more)]))
        positions (zipmap (map first args) (range))
        id-form (when-not (= kind :factor)
                  (when-let [i (:id positions)] (second (nth args i))))]
    [:site {:kind (if (= kind :choose) (if (contains? positions :observe) :observed :latent) kind)
            :valid? valid? :positions positions :id-form id-form
            :address (or id-form [:loc line column])
            :loc (when line (bit-and 0x3fffffff (hash [(str (ns-name ns)) line column])))
            :dist-form law :ctor ctor}
     [dist (mapv #(resolve-arg (second %)) args)]]))

(defn resolve-form
  "Resolve a definition once. Caller-supplied macros remain explicit
  boundaries. Only Spindel can supply their actual expansion environment."
  [ns locals form]
  ;; Snapshot at definition time. Registrations made after task compilation
  ;; must not retroactively change the interpretation of an ordinary call.
  (let [effects (cps/effects)
        next-id (volatile! -1)]
    (letfn [(block [env forms] [:do nil (mapv #(node env %) forms)])
            (bindings [env op pairs body]
              (loop [env env pairs (seq pairs) ids []]
                (if pairs
                  (let [[name init & more] pairs
                        value (node env init)
                        id (vswap! next-id inc)]
                    (recur (assoc env name id) more (conj ids [id name value])))
                  [op ids (block env body)])))
            (closure [env form]
              ;; Conservative escape summary. Do not enter a function body.
              (let [xs (tree-seq #(and (coll? %) (not (and (seq? %) (= 'quote (first %))))) seq form)
                    sites? (some #(and (seq? %) (site-fns (qualified (target ns env (first %))))) xs)]
                [:closure (when sites? form) (vec (keep env (filter symbol? xs)))]))
            (function [env [_ & tail :as form]]
              (let [named? (symbol? (first tail))
                    env (if named? (assoc env (first tail) nil) env)
                    tail (if named? (rest tail) tail)
                    clauses (if (vector? (first tail)) [tail] tail)
                    summaries (mapv (fn [[params & body]]
                                      (closure (into env (zipmap params (repeat nil))) (vec body)))
                                    clauses)]
                [:closure (when (some second summaries) form)
                 (into [] (mapcat peek) summaries)]))
            (call [env form]
              (let [[f & args] form
                    v (target ns env f)
                    q (qualified v)]
                (cond
                  (site-fns q) (site ns (site-fns q) form #(node env %))
                  (spin-macros q) [:task nil (block env args)]
                  ;; Registered breakpoints take precedence over expansion
                  ;; even when their Var is also a macro, as in partial-cps.
                  (contains? effects q)
                  [:effect (cps/canonical q) (mapv #(node env %) args)]
                  (and (:macro (meta v)) (not= "clojure.core" (namespace q)) (not (graph-macros q)))
                  [:opaque-macro q (closure env form)]
                  (:macro (meta v))
                  (let [body (node env (binding [*ns* ns] (macroexpand-1 form)))]
                    (if (trusted-macros q) body [:macro q body]))
                  (and q (= "org.replikativ.foerster.dist" (namespace q))
                       (::dist/constructor (meta v)))
                  [:constructor q (mapv #(node env %) args)]
                  ;; Resolve the host class in the definition's namespace.
                  ;; A namespace alias, local or unrelated import is no proof.
                  (and (nil? q) (not (contains? env f))
                       (fold/math-call? f (count args))
                       (nil? (get (ns-aliases ns) (symbol (namespace f))))
                       (identical? java.lang.Math (ns-resolve ns (symbol (namespace f)))))
                  [:math (symbol "java.lang.Math" (name f)) (mapv #(node env %) args)]
                  :else [:call [q f (when-not q (node env f))] (mapv #(node env %) args)])))
            (node [env x]
              (cond
                (symbol? x) [:ref (get env x x)]
                (and (seq? x) (seq x))
                (let [[op & args] x]
                  (case op
                    quote [:quote (first args)]
                    var [:var]
                    do (block env args)
                    let* (bindings env :let (first args) (rest args))
                    loop* (bindings env :loop (first args) (rest args))
                    recur [:recur nil (mapv #(node env %) args)]
                    if (let [[test then else] args]
                         [:if (nil? else) (mapv #(node env %) [test then else])])
                    case* (let [[test _ _ default arms] args]
                            [:case (node env test) (mapv #(node env %) (cons default (map second (vals arms))))])
                    fn* (function env x)
                    letfn* (let [[pairs & body] args
                                 names (take-nth 2 pairs)
                                 scoped (into env (zipmap names (repeatedly #(vswap! next-id inc))))]
                             [:letfn (mapv #(node scoped %) (take-nth 2 (rest pairs)))
                              (block scoped body)])
                    (try catch finally throw new set! . monitor-enter monitor-exit)
                    [:host (when (and (= op 'try) (some #(and (seq? %) (= 'catch (first %))) args)) x)
                     (mapv #(node env %) args)]
                    (if (special-symbol? op) [:opaque x] (call env x))))
                (map? x) [:map nil (mapv #(node env %) (mapcat identity x))]
                (vector? x) [:vector nil (mapv #(node env %) x)]
                (set? x) [:set nil (mapv #(node env %) x)]
                :else [:literal x]))]
      (node (zipmap locals locals) form))))
