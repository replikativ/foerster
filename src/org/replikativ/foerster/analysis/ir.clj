(ns org.replikativ.foerster.analysis.ir
  "Definition-local, structured operations [op data operands]. Operands are
  ordered. Branch arms and loop bodies are nested blocks, never eager inputs.
  Local references name an integer binding, parameters retain their symbols.
  Keep source forms only for diagnostics and public graph annotations."
  (:require [org.replikativ.foerster.analysis.fold :as fold]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.spindel.compiler.frontend :as frontend]))

(def ^:private site-fns
  '{org.replikativ.foerster.effects/sample :choose
    org.replikativ.foerster.core/sample :choose
    org.replikativ.foerster.effects/observe :observed
    org.replikativ.foerster.core/observe :observed
    org.replikativ.foerster.effects/choose :choose
    org.replikativ.foerster.effects/factor :factor
    org.replikativ.foerster.core/factor :factor})

(def ^:private graph-macros
  ;; These framework wrappers expand without the caller's lexical
  ;; environment. Inspect their bodies for dependencies only. They remain
  ;; boundaries for static execution, including the effects they introduce.
  '#{clojure.core/fn clojure.core/letfn clojure.core/when-let clojure.core/if-let
     clojure.core/and clojure.core/or clojure.core/cond clojure.core/case
     clojure.core/doseq clojure.core/dotimes clojure.core/for
     org.replikativ.spindel.core/with-path
     org.replikativ.spindel.impl.engine/with-path
     org.replikativ.foerster.runtime.async/await-op
     org.replikativ.foerster.tracked/tracked
     org.replikativ.foerster.tracked/tracked-with
     org.replikativ.foerster.tracked/frame-body
     org.replikativ.foerster.tracked/keyed})

(defn- site
  "Resolve the law and argument positions once. The argument vector
  preserves source order, including choose's optional observed value."
  [ns kind form [dist & operands]]
  (let [[_ law & more] form
        {:keys [line column]} (meta form)
        ctor (when (and (not= :factor kind) (= :constructor (first dist)))
               (symbol (name (second dist))))
        options (if (= kind :observed) (rest more) more)
        ks (take-nth 2 options)
        allowed (if (= kind :choose) #{:id :observe} #{:id})
        valid? (and (next form) (or (not= kind :observed) (seq more))
                    (even? (count options)) (= (count ks) (count (set ks))) (every? allowed ks))
        values (if (= kind :observed) (rest operands) operands)
        args (cond->> (map vector ks (take-nth 2 (rest options)) (take-nth 2 (rest values)))
               (= kind :observed) (cons [:observe (first more) (first operands)]))
        positions (zipmap (map first args) (range))
        id-form (when-not (= kind :factor)
                  (when-let [i (:id positions)] (second (nth args i))))]
    [:site {:kind (if (= kind :choose) (if (contains? positions :observe) :observed :latent) kind)
            :valid? valid? :positions positions :id-form id-form
            :address (or id-form [:loc line column])
            :loc (when line (bit-and 0x3fffffff (hash [(str (ns-name ns)) line column])))
            :dist-form law :ctor ctor}
     [dist (mapv peek args)]]))

(defn- project [ns locals form [op target args :as expr]]
  (case op
    :effect (if-let [kind (site-fns target)] (site ns kind form args) expr)
    :call
    (let [[q f callee] target]
      (cond
        (and q (= "org.replikativ.foerster.dist" (namespace q))
             (::dist/constructor (meta (find-var q))))
        [:constructor q args]
        ;; An unresolved host class must not be a shadowed local or alias.
        (and (nil? q) (= callee [:ref f]) (not (contains? locals f))
             (fold/math-call? f (count args))
             (nil? (get (ns-aliases ns) (symbol (namespace f))))
             (identical? java.lang.Math (ns-resolve ns (symbol (namespace f)))))
        [:math (symbol "java.lang.Math" (name f)) args]
        :else expr))))

(defn resolve-form [ns locals form]
  (frontend/resolve-form ns locals form
                         {:project (partial project ns (set locals))
                          :inspect-macro? graph-macros}))
