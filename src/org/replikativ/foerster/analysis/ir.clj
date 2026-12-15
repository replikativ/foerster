(ns org.replikativ.foerster.analysis.ir
  "Definition-local, structured operations [op data operands]. Operands are
  ordered. Branch arms and loop bodies are nested blocks, never eager inputs.
  Local references name an integer binding, parameters retain their symbols.
  Keep source forms only for diagnostics and public graph annotations."
  (:require [org.replikativ.foerster.dist :as dist]))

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

(defn- target [ns env f]
  (when (and (symbol? f) (not (contains? env f)))
    (let [v (try (ns-resolve ns f) (catch Exception _ nil))]
      (when (var? v) v))))

(defn- qualified [^clojure.lang.Var v]
  (when v (symbol (str (.-ns v)) (str (.-sym v)))))

(defn resolve-form
  "Resolve a definition once. Caller-supplied macros remain explicit
  boundaries for automatic execution even after graph analysis expands them."
  [ns locals form]
  (let [next-id (volatile! -1)]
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
              (let [xs (tree-seq coll? seq form)
                    sites? (some #(and (seq? %) (site-fns (qualified (target ns env (first %))))) xs)]
                [:closure (when sites? form) (vec (keep env (filter symbol? xs)))]))
            (call [env form]
              (let [[f & args] form
                    v (target ns env f)
                    q (qualified v)]
                (cond
                  (site-fns q) [:site [(site-fns q) form] (mapv #(node env %) args)]
                  (spin-macros q) [:task nil (block env args)]
                  (:macro (meta v))
                  (let [body (node env (binding [*ns* ns] (macroexpand-1 form)))]
                    (if (trusted-macros q) body [:macro q body]))
                  (and q (= "org.replikativ.foerster.dist" (namespace q))
                       (::dist/constructor (meta v)))
                  [:constructor q (mapv #(node env %) args)]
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
                    fn* (closure env x)
                    letfn* (let [names (take-nth 2 (first args))]
                             [:letfn (closure env x) (block (into env (zipmap names names)) (rest args))])
                    (try catch finally throw new set! . monitor-enter monitor-exit)
                    [:host (when (and (= op 'try) (some #(and (seq? %) (= 'catch (first %))) args)) x)
                     (mapv #(node env %) args)]
                    (if (special-symbol? op) [:opaque x] (call env x))))
                (map? x) [:map nil (mapv #(node env %) (mapcat identity x))]
                (vector? x) [:vector nil (mapv #(node env %) x)]
                (set? x) [:set nil (mapv #(node env %) x)]
                :else [:literal x]))]
      (node (zipmap locals locals) form))))
