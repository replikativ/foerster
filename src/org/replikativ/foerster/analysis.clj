(ns org.replikativ.foerster.analysis
  "The structure of a model, read from its source: which sites it has, what
  each one reads, and the facts an inference plan can be derived from.

  `analyze` walks the macro-expanded body of a model (a `task` or `spin` form, or the
  forms inside one) and returns its site graph:

    {:sites   {n {:kind :latent | :observed | :factor
                  :address [:y i]        ; the :id form, symbols are loop variables;
                                         ; [:loc line col] for a site without :id
                  :dist {:ctor normal :args [{:form mu :reads #{0} :exact 0} …]}
                  :reads #{0}            ; sites its distribution's arguments read
                  :control #{}           ; sites that decide whether it runs
                  :loops [2]}}           ; enclosing loops, innermost last
     :loops   {2 {:bindings [i] :sites #{1} :carried #{} :kind :plate | :sequential}}
                 ; :carried: its sites a later iteration reads
     :unknown [{:reason :closure :form …}]}

  A site's value reads the sites its arguments were computed from: the
  analysis follows locals through let, loop, if and calls, over-approximating
  a call's result as reading everything its arguments read. A loop whose
  recurring values read none of its own sites runs independent iterations (a
  plate); otherwise it is sequential. What the walk cannot see — a site in a
  closure, which the task macro cannot see either — is listed under
  `:unknown`, never guessed.

  Every value also carries its expression of the model's inputs, constants
  and sites (a site's argument's `:expr`, sites written {:site n}) as far as
  the walk can write it: through `pure-fns` and `Math` calls, `if`, and
  collections. That is the argument's link function; `affine` reads a + b·x
  off it.

  `facts` derives from the graph: the support of each site, finite latent
  sites, plates, conjugate pairs (`foerster.model.conjugate`'s families, and a
  Normal mean affine in a Normal prior, `:normal-affine` with each child's
  link and the sites it is conditional on) and Markov blankets. A latent
  site whose value, or a value computed from it, goes anywhere but a
  distribution's argument or the model's result — an impure call, a
  closure, the next iteration — escapes and is not collapsed. `explain`
  prints both."
  (:require [clojure.set :as set]
            [clojure.string :as str]
            [org.replikativ.foerster.analysis.fold :as fold]
            [org.replikativ.foerster.dist :as dist]
            ;; `model` expands to a task
            [org.replikativ.spindel.core]
            [org.replikativ.foerster.runtime.region :as region]))

;; -----------------------------------------------------------------------------
;; What the walk recognizes
;; -----------------------------------------------------------------------------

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

(def ^:private dist-ns "org.replikativ.foerster.dist")

(def support
  "The support of a distribution, by its constructor in `foerster.dist`."
  '{normal :real, cauchy :real, student-t :real, mvn :real-vector
    uniform :interval
    exponential :positive, gamma :positive, half-normal :positive,
    half-cauchy :positive, log-normal :positive, chi-squared :positive
    beta :unit-interval, dirichlet :simplex
    poisson :count, negative-binomial :count
    bernoulli :finite, flip :finite, binomial :finite, binomial-logit :finite, discrete :finite,
    categorical :finite, uniform-discrete :finite})

(def continuous #{:real :real-vector :interval :positive :unit-interval :simplex})

(def conjugate-families
  "Prior constructor → likelihood constructor → [the likelihood argument the
  parameter must be, exactly; `foerster.model.conjugate` family]."
  '{beta {bernoulli [0 :beta-bernoulli] flip [0 :beta-bernoulli] binomial [1 :beta-binomial]}
    gamma {poisson [0 :gamma-poisson]}
    normal {normal [0 :normal-mean]}
    dirichlet {discrete [0 :dirichlet-discrete]}})

(def implemented-families
  "Families `foerster.model.conjugate` implements."
  #{:normal-mean :beta-bernoulli :gamma-poisson :dirichlet-discrete})

;; -----------------------------------------------------------------------------
;; The walk
;; -----------------------------------------------------------------------------

;; A value is {:reads #{site …} :exact site-or-nil :expr e}: the sites it was
;; computed from, the site whose value it is, unchanged, if it is one, and the
;; expression it is of the model's inputs, constants and sites — its link
;; function — when the walk can write it (else nil). In an expression a
;; latent site n is {:site n}; operators are qualified symbols.
(def ^:private const {:reads #{} :exact nil :expr nil})

(defn- reads [& vs]
  (let [required (keep ::required vs)]
    (cond-> {:reads (reduce set/union #{} (map :reads vs)) :exact nil :expr nil}
      (seq required) (assoc ::required (reduce set/union required)))))

(def pure-fns
  "Functions whose result is their expression of their arguments: a value
  passed to one does not go anywhere else (`facts`' escape check), and its
  result has an expression (`affine`)."
  (into '#{clojure.core/+ clojure.core/- clojure.core/* clojure.core// clojure.core/inc
           clojure.core/dec clojure.core/max clojure.core/min clojure.core/abs clojure.core/double
           clojure.core/long clojure.core/int clojure.core/float clojure.core/not clojure.core/=
           clojure.core/not= clojure.core/< clojure.core/> clojure.core/<= clojure.core/>=
           clojure.core/zero? clojure.core/pos? clojure.core/neg? clojure.core/nth clojure.core/get
           clojure.core/first clojure.core/second clojure.core/count clojure.core/vector
           clojure.core/conj clojure.core/assoc clojure.core/identity clojure.core/hash-map
           clojure.core/sqrt clojure.core/exp clojure.core/log
           org.replikativ.foerster.dist/lgamma}
        (map #(symbol "org.replikativ.foerster.dist" (name %)))
        (keys support)))

(defn- scalar? [v]
  (or (number? v) (keyword? v) (boolean? v) (string? v) (nil? v) (char? v)))

(defn- known
  "Reify narrow primitive constants with their casts. The host reader
  otherwise widens them and can change Java overload selection."
  [v expr]
  {:reads #{} :exact nil :expr (cond
                                 (instance? Integer v) (list 'clojure.core/int (long v))
                                 (instance? Float v) (list 'clojure.core/float (double v))
                                 (scalar? v) v
                                 :else expr) :known? true :value v
   ::inert (region/inert? v)})

(defn- resolve-sym
  "The fully qualified symbol `sym` names in `ns`, or nil for a local, a
  special form, a class or an unresolvable name."
  [ns locals sym]
  (when (and (symbol? sym) (not (contains? locals sym)))
    (let [v (try (ns-resolve ns sym) (catch Exception _ nil))]
      (when (var? v) (symbol (str (.-ns ^clojure.lang.Var v)) (str (.-sym ^clojure.lang.Var v)))))))

(defn- macro? [ns locals sym]
  (when (and (symbol? sym) (not (contains? locals sym)))
    (let [v (try (ns-resolve ns sym) (catch Exception _ nil))]
      (and (var? v) (:macro (meta v))))))

(defn- binding-syms
  "The symbols a let*/loop* binding vector binds (already destructured by the
  macros that expand to them)."
  [bvec]
  (take-nth 2 bvec))

(defn- options [opts]
  (when (even? (count opts)) (apply hash-map opts)))

(declare walk)

(defn- escape!
  "Note that the value `v` — a latent site's value, or one computed from it
  by `pure-fns` — goes somewhere other than a distribution's argument or the
  model's result: every site it reads escapes."
  [{:keys [state record?]} v how]
  (when record?
    (doseq [n (:reads v) :when (integer? n)]
      (swap! state update-in [:escapes n] (fnil conj #{}) how)))
  v)

(defn- walk-args
  "The arguments of a call: each one a value the call computes with."
  [st forms how]
  (apply reads (map #(escape! st (walk st %) how) forms)))

(defn- decline! [reason]
  (throw (ex-info "Model requires trace execution" {:type ::trace-required :reason reason})))

(defn- law-constructor? [q]
  (and q (= dist-ns (namespace q)) (::dist/constructor (meta (find-var q)))))

(defn- opaque!
  "Stop automatic inspection immediately. Explicit compilation retains
  site diagnostics too. Plain dependency analysis keeps walking."
  [{:keys [automatic? site-ref record? state]} reason]
  (cond
    automatic? (decline! reason)
    (and site-ref record?) (swap! state update :unknown conj {:reason reason})))

(defn- record-site!
  "Record the site of `(f args…)` and return its value."
  [{:keys [state] :as st} kind form args]
  (let [[dist-form & more] args
        [value-form opts] (case kind
                            :observed [(first more) (rest more)]
                            [nil more])
        _ (when (and (:site-ref st)
                     (not (and (seq args) (or (not= kind :observed) (seq more))
                               (even? (count opts))
                               (= (count opts) (* 2 (count (options opts))))
                               (every? (case kind :choose #{:id :observe} :factor (if (:automatic? st) #{} #{:id}) #{:id})
                                       (take-nth 2 opts)))))
            (decline! :site-options))
        opts (options opts)
        value-form (if (= kind :choose) (:observe opts) value-form)
        kind (if (= kind :choose) (if (contains? opts :observe) :observed :latent) kind)
        ;; Only declared constructors yield law arguments. Analyze factors
        ;; and all other expressions through the normal expression rules.
        [ctor dist-args] (when (and (not= :factor kind) (seq? dist-form) (symbol? (first dist-form)))
                           (let [q (resolve-sym (:ns st) (:locals st) (first dist-form))]
                             (when q [q (rest dist-form)])))
        ctor (when (law-constructor? ctor) (symbol (name ctor)))
        arg-values (if ctor
                     (mapv (fn [a] (assoc (walk st a) :form a)) dist-args)
                     [(assoc (escape! st (walk st dist-form) :distribution) :form dist-form)])
        before-args (count (:sites @state))
        value (when (= :observed kind) (escape! st (walk st value-form) :observed-value))
        id-form (when-not (= kind :factor) (:id opts))
        id-value (when id-form (walk st id-form))
        ;; Factor IDs are discarded by the compiled scorer. Only a literal
        ;; is safe to ignore without inspecting its evaluation.
        _ (when (and (:site-ref st) (= kind :factor) (contains? opts :id)
                     (not (keyword? (:id opts))))
            (decline! :site-options))
        ;; Laws, including let-bound ones, are emitted at the scoring site.
        ;; A nested site in a later operand could run before validation.
        _ (when (and (:site-ref st) (< before-args (count (:sites @state))))
            (decline! :nested-site-after-law))
        _ (when (and (:automatic? st) (:record? st) (not= kind :factor)
                     (not (and (:known? id-value) (:value id-value))))
            (decline! :implicit-or-dynamic-address))
        n (count (:sites @state))
        site {:kind kind
              :address (cond (:known? id-value) (:value id-value)
                             id-form id-form
                             :else [:loc (:line (meta form)) (:column (meta form))])
              :structural? (nil? id-form)
              ;; where it is written, as a site's runtime payload has it
              ;; (`:site`: spindel's call-site hash of ns, line and column)
              :loc (when (:line (meta form))
                     (bit-and 0x3fffffff (hash [(str (ns-name (:ns st))) (:line (meta form)) (:column (meta form))])))
              :dist (cond-> {:args arg-values}
                      ;; A supplied law has no constructor syntax. Record the
                      ;; capability without retaining the input in the graph.
                      (and (:unroll-plates? st) (= kind :latent) (nil? ctor)
                           (let [{:keys [known? expr value]} (first arg-values)]
                             (and known? (symbol? expr) (dist/distribution? value)
                                  (dist/continuous? value))))
                      (assoc :continuous? true)
                      ctor (assoc :ctor ctor)
                      (not ctor) (assoc :expr dist-form))
              :reads (reduce set/union (or (:reads value) #{}) (map :reads arg-values))
              ;; an observed site's value, when the walk knows it
              :observed (when (:known? value) {:value (:value value)})
              :address-reads (or (:reads id-value) #{})
              :control (:control st)
              ;; the tests of the enclosing ifs a run must pass, [expr branch]
              :path (:path st)
              :loops (mapv :id (:loops st))
              ;; the iteration of each enclosing unrolled loop
              :iterations (into {} (keep (fn [{:keys [id iter]}] (when iter [id iter]))) (:loops st))}]
    (when-let [probe (:probe st)]
      (swap! probe conj (set/union (:reads site) (:control site))))
    (when (:record? st)
      (swap! state update :sites assoc n site)
      (doseq [{:keys [id]} (:loops st)]
        (swap! state update-in [:loops id :sites] (fnil conj #{}) n)))
    (case kind
      :latent {:reads #{n} :exact n :expr (if-let [ref (:site-ref st)] (ref n) {:site n})}
      :observed (or value const)
      const)))

(def unroll-budget
  "Iterations a sequential loop with known control is unrolled up to."
  1000)

(defn- bind [st syms vals frame record?]
  (-> st
      (assoc :record? record?)
      (update :env into (map vector syms vals))
      (update :loops conj frame)))

(defn- sequential-loop?
  "Whether a site in the body of a loop reads a value one of its variables
  carries from a site of an earlier iteration. `vals` are the variables'
  fixpoint values; sites met in passes that do not record are numbered
  `n0` and up."
  [st syms vals body n0]
  (let [tag (gensym "probe")
        probe (atom [])
        carrying (set (keep (fn [[sym v]] (when (some #(and (integer? %) (>= % n0)) (:reads v)) sym))
                            (map vector syms vals)))
        marked (mapv (fn [v sym] (update v :reads conj [:via tag sym])) vals syms)]
    (walk (-> (bind st syms marked {:id nil :recurs (atom [])} false) (assoc :probe probe))
          (cons 'do body))
    (boolean (some (fn [rs] (some #(and (vector? %) (= tag (second %)) (contains? carrying (nth % 2))) rs))
                   @probe))))

(defn- iterations
  "The loop variables' values of each iteration of a loop whose control is
  known (each recur decided by known tests), or nil past `unroll-budget`."
  [st syms inits body]
  (loop [vals inits acc []]
    (when (<= (count acc) unroll-budget)
      (let [recurs (atom [])]
        (walk (-> (bind st syms vals {:id nil :recurs recurs} false) (dissoc :probe)) (cons 'do body))
        (let [rs @recurs]
          (cond (empty? rs) (conj acc vals)
                (or (next rs) (:uncertain? (first rs))) nil
                :else (recur (:vals (first rs)) (conj acc vals))))))))

(defn- walk-loop
  "loop*. A sequential loop whose control is known (`specialize`) is unrolled:
  its body is walked once per iteration with the variables' values, so its
  sites get concrete addresses and iteration-level edges. Otherwise iterate
  the body until what the loop variables read is stable, then walk it once
  more recording sites; in that walk each loop variable also reads a marker
  [:via loop sym], so a site that reads a value carried from an earlier
  iteration can be told from one that reads its own iteration's."
  [{:keys [state] :as st} [_ bvec & body]]
  (let [syms (vec (binding-syms bvec))
        record? (:record? st)
        n0 (count (:sites @state))
        [st inits] (reduce (fn [[st acc] [s init]]
                             (let [v (walk st init)]
                               [(-> st (update :env assoc s v) (update :locals conj s)) (conj acc v)]))
                           [st []] (partition 2 bvec))
        body-pass (fn [vals record? frame]
                    (let [recurs (atom [])
                          result (walk (bind st syms vals (assoc frame :recurs recurs) record?) (cons 'do body))]
                      [result @recurs]))
        vals (loop [vals inits k 0]
               (let [[_ recurs] (body-pass vals false {:id nil})
                     vals' (mapv (fn [v i] (apply reads v (map #(nth (:vals %) i const) recurs)))
                                 vals (range (count syms)))]
                 (cond
                   (= (map :reads vals') (map :reads vals)) vals'
                   ;; no fixpoint: what the loop carries is not known, so
                   ;; nothing about it may be relied on
                   (> k 20) (do (when (:record? st)
                                  (swap! state update :unknown conj {:reason :loop-not-converged :bindings syms}))
                                vals')
                   :else (recur vals' (inc k)))))
        unrolled (when (and record? (every? :known? inits)
                            (or (:unroll-plates? st) (sequential-loop? st syms vals body n0)))
                   (iterations st syms inits body))
        id (when record? (let [id (count (:loops @state))]
                           (swap! state assoc-in [:loops id] {:bindings syms :sites #{}})
                           id))]
    (cond
      unrolled
      ;; the dry run decided the iterations; the recorded walk threads its
      ;; own recur values, whose sites are the recorded ones
      (let [result (loop [vals inits k 0]
                     (let [[result recurs] (body-pass vals true {:id id :iter k})]
                       (if (seq recurs) (recur (:vals (first recurs)) (inc k)) result)))]
        (swap! state update-in [:loops id] assoc :unrolled (count unrolled))
        result)

      record?
      (let [marked (mapv (fn [v s] (-> v (update :reads conj [:via id s]) (assoc :expr s))) vals syms)
            [result _] (body-pass marked true {:id id})]
        (swap! state assoc-in [:loops id :carried] (zipmap syms (map :reads vals)))
        result)

      :else (first (body-pass vals false {:id nil})))))

(defn- vector-slots
  "Keep a projection only when every element is already a scalar constant
  or a direct site read. Dropping an arbitrary pure expression could suppress
  an exception. Never infer slots from a user-supplied collection."
  [value st prefix elements]
  (if (and (:site-ref st)
           (every? #(or (some? (:exact %)) (and (:known? %) (scalar? (:value %)))) elements))
    (assoc value ::slots (into prefix elements))
    value))

(defn- specialize-call [st q vs result]
  (let [[v i] vs
        slots (::slots v)]
    (cond
      (= q 'clojure.core/vector) (vector-slots result st [] vs)
      (and slots (= q 'clojure.core/conj) (next vs))
      (vector-slots result st slots (rest vs))

      (and slots (= q 'clojure.core/nth) (= 2 (count vs))
           (:known? i) (integer? (:value i)) (<= 0 (:value i)) (< (:value i) (count slots)))
      (nth slots (:value i))

      :else result)))

(defn- require-evaluation
  "Record an evaluation at its source, before a binding, do or recur can
  discard the value. Pure calls can still throw. Folded values, direct site
  reads and proven vector slots have already discharged that obligation."
  ([st v] (require-evaluation st v :expression))
  ([{:keys [site-ref record? state]} v kind]
   (if (and site-ref record? (not (:known? v)) (nil? (:exact v)) (not (::slots v)))
     (let [id (Object.)]
       (swap! state update ::required (fnil conj #{}) id)
       (when (= kind :constructor)
         (swap! state update ::constructors (fnil conj #{}) id))
       (update v ::required (fnil conj #{}) id))
     v)))

(defn- branch-reads
  "Dependencies may come from either arm. An eager evaluation from before
  the branch must survive in the test or BOTH arms. An evaluation local
  to one arm only needs to survive within that arm."
  [before t a b]
  (let [v (reads t a b)]
    (if-let [all (::required v)]
      (assoc v ::required
             (set/union (set/difference all before)
                        (or (::required t) #{})
                        (set/intersection (or (::required a) #{}) (or (::required b) #{}))))
      v)))

(defn- walk-call [{:keys [ns locals env] :as st} form]
  (let [[f & args] form
        q (resolve-sym ns locals f)]
    (cond
      (contains? site-fns q) (record-site! st (site-fns q) form args)

      (contains? spin-macros q) (do (opaque! st :nested-task) (walk st (cons 'do args)))

      (macro? ns locals f)
      (if (and (:site-ref st) (not ('#{clojure.core/let clojure.core/loop clojure.core/when
                                       clojure.core/when-not clojure.core/if-not} q)))
        (decline! :unknown-macro)
        (walk st (binding [*ns* ns] (macroexpand-1 form))))

      ;; A constructor can validate even constant parameters. Retain
      ;; the call as an expression and require it to reach a site.
      (and (:site-ref st) (law-constructor? q))
      (let [vs (mapv #(walk st %) args)
            v (assoc (apply reads vs) :expr (when (every? (comp some? :expr) vs)
                                              (cons q (map :expr vs))))]
        (require-evaluation st v :constructor))

      (or (contains? pure-fns q) (and (nil? q) (fold/math-call? f (count args))
                                      (not (contains? locals f))
                                      (nil? (get (ns-aliases ns) (symbol (namespace f))))
                                      (identical? java.lang.Math (ns-resolve ns (symbol (namespace f))))))
      (let [vs (mapv #(walk st %) args)
            exprs (map :expr vs)
            expr (when (every? some? exprs) (cons (or q (symbol "java.lang.Math" (name f))) exprs))
            folded (when (and q (every? ::inert vs))
                     (fold/evaluate q (mapv :value vs)))]
        (when (and (:site-ref st) (= ::fold/ambiguous folded))
          (decline! :ambiguous-constant))
        (when (:automatic? st)
          (when (= ::fold/failed folded) (decline! :failed-constant))
          (when (and (= q 'org.replikativ.foerster.dist/lgamma) (not (dist/standard-lgamma?)))
            (decline! :replaced-function)))
        (require-evaluation st
                            (specialize-call st q vs (if (vector? folded)
                                                       (known (first folded) expr)
                                                       (assoc (apply reads vs) :expr expr)))))

      :else
      (do (opaque! st :unknown-call)
          (reads (if (symbol? f) (get env f const) (walk st f))
                 (walk-args st args {:call f}))))))

(defn- contains-site? [{:keys [ns locals]} form]
  (some (fn [x] (and (seq? x) (symbol? (first x))
                     (contains? site-fns (resolve-sym ns locals (first x)))))
        (tree-seq coll? seq form)))

(defn- check-literal-keys!
  "Rebuilding a literal must not silently deduplicate its keys after
  specialization. Leave duplicate checking to the original model."
  [{:keys [site-ref record? state]} values]
  (when (and site-ref record? (> (count values) 1))
    (let [expressions (keep :expr values)
          constants (map :value (filter :known? values))
          duplicates? #(and (next %) (not (apply distinct? %)))]
      (when (or (duplicates? expressions) (duplicates? constants))
        (swap! state update :unknown conj {:reason :collapsed-literal})))))

(defn walk
  "The value `form` computes, recording the sites it runs into `(:state st)`."
  [{:keys [env state] :as st} form]
  (cond
    ;; a name not bound in the model: an input or a global
    (symbol? form) (or (get env form)
                       (do (opaque! st :free-variable)
                           {:reads #{} :exact nil :expr form}))

    (and (seq? form) (seq form))
    (let [[op & args] form]
      (when (and (special-symbol? op)
                 (or (:automatic? st) (not= op 'quote))
                 (not (contains? '#{do let* loop* recur if} op)))
        (opaque! st :unsupported-form))
      (case op
        quote (known (second form) form)
        var const
        do (if (seq args) (do (doseq [a (butlast args)] (walk st a)) (walk st (last args))) const)
        let* (let [[bvec & body] args
                   st' (reduce (fn [st [s init]]
                                 (-> st (update :env assoc s (walk st init)) (update :locals conj s)))
                               st (partition 2 bvec))]
               (walk st' (cons 'do body)))
        loop* (walk-loop st form)
        ;; in an unrolled loop a recur value only binds the next iteration's
        ;; variable, which the walk follows; elsewhere it is carried unseen
        recur (let [unrolled? (:iter (peek (:loops st)))
                    vals (mapv #(let [v (walk st %)] (if unrolled? v (escape! st v :loop-carry))) args)]
                (when-let [{:keys [recurs]} (peek (:loops st))]
                  (swap! recurs conj {:vals vals :uncertain? (:uncertain? st)}))
                const)
        if (let [[test then else] args
                 t (walk st test)]
             (if (:known? t)
               ;; a known test: only the branch taken runs
               (walk st (if (:value t) then else))
               (let [st' (-> st (update :control set/union (:reads t)) (assoc :uncertain? true))
                     before (::required @state #{})
                     a (walk (update st' :path conj [(:expr t) true]) then)
                     b (walk (update st' :path conj [(:expr t) false]) else)]
                 (assoc (branch-reads before t a b)
                        :expr (when (and (some? (:expr t)) (some? (:expr a))
                                         (or (nil? else) (some? (:expr b))))
                                (list 'if (:expr t) (:expr a) (:expr b)))))))
        case* (let [[_e _shift _mask default imap] (rest form)
                    t (walk st (second form))
                    st' (-> st (update :control set/union (:reads t)) (assoc :uncertain? true))]
                (apply reads t (walk st' default) (map #(walk st' (second %)) (vals imap))))
        fn* (let [captured (keep env (filter symbol? (tree-seq coll? seq form)))]
              (when (contains-site? st form)
                (swap! state update :unknown conj {:reason :closure :form form}))
              (doseq [v captured] (escape! st v :closure))
              ;; a closure reads what it closes over
              (apply reads captured))
        letfn* (do (when (contains-site? st form)
                     (swap! state update :unknown conj {:reason :closure :form form}))
                   (walk st (cons 'do (rest args))))
        ;; a caught exception continues the run on a path that depends on
        ;; values the walk does not follow
        try (do (when (and (:record? st)
                           (some #(and (seq? %) (= 'catch (first %))) args))
                  (swap! state update :unknown conj {:reason :try-catch :form form}))
                (walk-args st args :host))
        (catch finally throw new set! . monitor-enter monitor-exit)
        (walk-args st args :host)
        (walk-call st form)))

    ;; a collection holds its elements: where they go is where it goes
    (map? form) (let [ks (mapv #(walk st %) (keys form))
                      vs (mapv #(walk st %) (vals form))]
                  (check-literal-keys! st ks)
                  (require-evaluation
                   st
                   (cond-> (assoc (apply reads (concat ks vs))
                                  :expr (when (every? (comp some? :expr) (concat ks vs))
                                          (zipmap (map :expr ks) (map :expr vs))))
                     (every? :known? (concat ks vs))
                     (assoc :known? true :value (zipmap (map :value ks) (map :value vs))))))
    (coll? form) (let [vs (mapv #(walk st %) form)
                       rebuild (fn [xs] (cond (vector? form) (vec xs) (set? form) (set xs) :else nil))
                       value (cond-> (assoc (apply reads vs) :expr (when (every? (comp some? :expr) vs)
                                                                     (rebuild (map :expr vs))))
                               (and (every? :known? vs) (or (vector? form) (set? form)))
                               (assoc :known? true :value (rebuild (map :value vs)))
                               (and (vector? form) (every? ::inert vs)) (assoc ::inert true))]
                   (cond
                     (vector? form) (vector-slots value st [] vs)
                     (set? form) (do (check-literal-keys! st vs) (require-evaluation st value))
                     :else value))
    :else (known form form)))

;; -----------------------------------------------------------------------------
;; Graph and facts
;; -----------------------------------------------------------------------------

(defn analyze-form
  "The site graph of a model's body `form` (see the namespace doc), symbols
  resolved in `ns` (default `*ns*`). `locals` are the model's inputs: names
  bound outside the form, which read no site; `known` {sym value} those
  whose values are given (`specialize`). `symbolic` parameters remain in
  emitted expressions without supplying values at analysis time."
  ([form] (analyze-form form nil))
  ([form {:keys [ns locals unroll-plates? site-ref automatic? symbolic] given :known :or {ns *ns*}}]
   (let [state (atom {:sites {} :loops {} :unknown [] :escapes {}})
         st {:ns (the-ns ns) :locals (into (into (set locals) symbolic) (keys given))
             :env (into (into {} (for [sym symbolic] [sym (assoc const :expr sym)]))
                        (for [[sym v] given] [sym (known v sym)]))
             :control #{} :path [] :loops [] :state state :record? true
             :unroll-plates? unroll-plates? :site-ref site-ref :automatic? automatic?}
         result (walk st form)
         {:keys [sites loops unknown escapes]} @state
         marker? vector?
         strip (fn [xs] (into #{} (remove marker?) xs))]
     ;; A symbolic loop has no concrete evaluation paths. The compiler
     ;; reports :unresolved-loop for that graph before emitting any code.
     (when-let [required (and (every? :unrolled (vals loops)) (::required @state))]
       (let [site-args (mapcat #(get-in % [:dist :args]) (vals sites))
             remaining (reduce set/difference required (keep ::required site-args))]
         (when (some remaining (::constructors @state))
           (decline! :unused-constructor))
         (when (seq (set/difference remaining (or (::required result) #{})))
           (decline! :discarded-expression))))
     {:sites (into {} (for [[n s] sites]
                        [n (-> s
                               (update :reads strip)
                               (update :control strip)
                               (update :address-reads strip)
                                 ;; a known argument keeps its value if it is a scalar
                               (update-in [:dist :args]
                                          (fn [as] (mapv #(cond-> (update (dissoc % ::slots ::required ::inert) :reads strip)
                                                            (not (scalar? (:value %))) (dissoc :value))
                                                         as)))
                               (cond-> (escapes n) (assoc :escapes (escapes n))))]))
      :loops (into {} (for [[id l] loops]
                        (let [;; the loop's sites whose values a site of the loop
                                ;; reads in a later iteration
                              carried (if (:unrolled l)
                                        (into #{}
                                              (for [n (:sites l)
                                                    m (concat (:reads (sites n)) (:control (sites n)))
                                                    :when (and (integer? m) (contains? (:sites l) m)
                                                               (< (get-in sites [m :iterations id])
                                                                  (get-in sites [n :iterations id])))]
                                                m))
                                        (into #{}
                                              (for [n (:sites l)
                                                    m (concat (:reads (sites n)) (:control (sites n)))
                                                    :when (and (marker? m) (= id (second m)))
                                                    c (set/intersection (get (:carried l) (nth m 2)) (:sites l))]
                                                c)))]
                          [id (cond-> {:bindings (:bindings l)
                                       :sites (:sites l)
                                       :carried carried
                                       :kind (if (seq carried) :sequential :plate)}
                                (:unrolled l) (assoc :unrolled (:unrolled l)))])))
      :unknown unknown
        ;; the model's value: known, or its expression of the sites
      :result (cond (:known? result) {:value (:value result)}
                    (some? (:expr result)) {:expr (:expr result)})})))

(defmacro analyze
  "The site graph of the model `body` (a `task` or `spin` form or the forms inside one),
  analyzed where it is written. Locals in scope are its inputs."
  [& body]
  `(quote ~(analyze-form (if (next body) (cons 'do body) (first body))
                         {:ns *ns* :locals (keys &env)})))

(def ^:dynamic *probe*
  "Bound by `applied`: a `model` called under it records [model args] here
  instead of making a task."
  nil)

(defn applied
  "[model args] when the model thunk `thunk` applies a `model`, or nil. The
  thunk is called once under a probe, in a world of its own released
  afterwards: a `model` makes no task then; any other task is given up."
  [thunk]
  (let [probe (volatile! nil)
        w (org.replikativ.spindel.core/world)]
    (try
      (org.replikativ.spindel.core/with-world w
        (binding [*probe* probe]
          (thunk)))
      (finally (org.replikativ.spindel.core/release-world! w)))
    @probe))

(defonce ^:private terminal-compiler (atom nil))

(defn ^:no-doc register-terminal-compiler!
  "Install the experimental compiler for a model's terminal body."
  [compile]
  (reset! terminal-compiler compile))

(defn ^:no-doc model-definition
  "Return the compiler's definition for the original closed model function."
  [f]
  (let [{::keys [definition owner]} (meta f)]
    (when (and (instance? clojure.lang.IPending owner) (realized? owner) (identical? f @owner))
      definition)))

(defmacro model
  "`(fn args (task body…))`, carrying the site graph of `body` as metadata
  (`graph-of`): a model whose structure inference can read. Called under
  `applied`'s probe it records itself and its arguments instead."
  [args & body]
  (let [inputs (concat (keys &env) (flatten args))
        g (analyze-form (cons 'do body) {:ns *ns* :locals inputs})
        token (gensym "region")
        compile (when (and (not (:ns &env)) (every? simple-symbol? args)) @terminal-compiler)
        definition (when (and compile (empty? &env) (not-any? #{'&} args))
                     (when-let [prepare (::prepare-definition (meta compile))]
                       (when-let [form (prepare *ns* args body)]
                         {:id (random-uuid) :ns (ns-name *ns*) :form form})))
        native (when compile (compile *ns* inputs body token))
        make (if native
               `(fn ~args
                  (let [~token (Object.)]
                    (region/model-task (org.replikativ.spindel.core/task ~@native) ~token)))
               `(fn ~args (org.replikativ.spindel.core/task ~@body)))]
    `(let [self# (promise)
           make# ~make
           f# (with-meta (fn [& xs#]
                           (if-let [probe# *probe*]
                             (vreset! probe# [@self# (vec xs#)])
                             (apply make# xs#)))
                (cond-> {::graph '~g ::owner self#
                         ::source {:ns '~(ns-name *ns*) :closed? ~(empty? &env) :params '~args :body '~body}}
                  ~(boolean definition) (assoc ::definition '~definition)))]
       (deliver self# f#)
       f#)))

(deftype ^:private ModelApplication [model args]
  clojure.lang.IFn
  (invoke [_] (apply model args))
  (applyTo [this xs] (clojure.lang.AFn/applyToHelper this xs)))

(defn- model-source [model]
  (let [{::keys [owner source]} (meta model)]
    (when-not (and source (instance? clojure.lang.IPending owner)
                   (realized? owner) (identical? model @owner))
      (throw (ex-info "Expected an original analysis/model" {:type ::invalid-model})))
    source))

(defn application
  "A zero-argument task factory for inference, with inspectable model and
  arguments. Evaluates arguments once and creates a fresh task on each call.
  Pass the original analysis/model function, not a wrapper."
  [model & args]
  (let [params (:params (model-source model))]
    (when-not (if (some #{'&} params)
                (>= (count args) (- (count params) 2))
                (= (count args) (count params)))
      (throw (ex-info "Wrong number of model arguments" {:type ::invalid-arity})))
    (ModelApplication. model (vec args))))

(defn application-parts
  "Return [model args] for an application, nil for opaque factories.
  Does not invoke the factory or inspect arbitrary function metadata."
  [factory]
  (when (instance? ModelApplication factory)
    [(.-model ^ModelApplication factory) (.-args ^ModelApplication factory)]))

(defn graph-of
  "The site graph a `model` carries, or nil."
  [f]
  (::graph (meta f)))

(defn specialize
  "The site graph of the `model` applied to `args`: its inputs are known, so
  supported intrinsics on inert constants are folded, an `if` with a known test
  walks only the branch taken, and a sequential loop whose control becomes
  known is unrolled (up to `unroll-budget` iterations) — its sites get
  concrete addresses, edges between iterations and `:iterations`. Plates stay
  symbolic. The model's parameters must be plain symbols."
  [model & args]
  (let [{:keys [ns params body]} (::source (meta model))]
    (when-not (and (every? simple-symbol? params) (not-any? #{'&} params))
      (throw (ex-info "specialize needs a model whose parameters are fixed simple symbols"
                      {:type ::destructured-params :params params})))
    (analyze-form (cons 'do body) {:ns ns :known (zipmap params args)})))

(defn ^:no-doc automatic-instance
  "Specialize only closed applications over inert inputs. Unlike dependency
  analysis, refuse opaque operations even when their results are discarded."
  ([model args site-ref] (automatic-instance model args site-ref 0))
  ([model args site-ref runtime-count]
   (let [{:keys [ns params body closed?]} (model-source model)]
     (when-not closed? (decline! :lexical-environment))
     (when-not (and (every? simple-symbol? params) (not-any? #{'&} params)
                    (= (count params) (count (set params))))
       (decline! :unsupported-parameters))
     (when-not (= (count params) (+ runtime-count (count args))) (decline! :invalid-arity))
     (when-not (every? region/inert? args) (decline! :opaque-input))
     (analyze-form (cons 'do body) {:ns ns :known (zipmap (drop runtime-count params) args)
                                    :symbolic (take runtime-count params)
                                    :unroll-plates? true :automatic? true :site-ref site-ref}))))

(defn ^:no-doc instance-with-site-ref
  "Allow compilers to distinguish latent reads from ordinary model data.
  Public graph consumers retain the familiar {:site n} representation."
  [model args site-ref]
  (let [{:keys [ns params body]} (::source (meta model))]
    (when-not (and (every? simple-symbol? params) (not-any? #{'&} params))
      (throw (ex-info "instance needs a model whose parameters are fixed simple symbols"
                      {:type ::destructured-params :params params})))
    (analyze-form (cons 'do body) {:ns ns :known (zipmap params args) :unroll-plates? true
                                   :site-ref site-ref})))

(defn instance
  "As `specialize`, but plates with known control are unrolled too: the
  model's instance graph for its data, one site per site a run meets. Its
  size grows with the data; for compiling a density (`foerster.inference.compiled`)."
  [model & args]
  (instance-with-site-ref model args nil))

(defn children
  "The sites that read site `n`, or run only depending on it."
  [sites n]
  (into #{} (keep (fn [[m s]] (when (or (contains? (:reads s) n) (contains? (:control s) n)) m))) sites))

;; -----------------------------------------------------------------------------
;; Link functions
;; -----------------------------------------------------------------------------

(defn- mentions? [e n]
  (boolean (some #(= {:site n} %) (tree-seq coll? seq e))))

(defn- plus [& xs]
  (let [k (reduce + 0 (filter number? xs))
        xs (cond-> (vec (remove number? xs)) (not (zero? k)) (conj k))]
    (case (count xs) 0 0 1 (first xs) (cons 'clojure.core/+ xs))))

(defn- times [& xs]
  (let [k (reduce * 1 (filter number? xs))
        xs (remove number? xs)]
    (cond (zero? k) 0
          (empty? xs) k
          :else (let [xs (cond->> xs (not (== 1 k)) (cons k))]
                  (if (next xs) (cons 'clojure.core/* xs) (first xs))))))

(defn linear
  "{:const a :coefs {n b}} with `e` = a + Σ b·xₙ over the sites `ns` it
  mentions, xₙ the value of site n and a and every b expressions mentioning
  none of `ns`; nil if `e` is not linear in them."
  [e ns]
  (let [dependent? (fn [x] (some #(mentions? x %) ns))
        scale (fn [k {:keys [const coefs]}]
                {:const (times k const) :coefs (update-vals coefs #(times k %))})
        sum (fn [parts]
              {:const (apply plus (map :const parts))
               :coefs (or (apply merge-with plus (map :coefs parts)) {})})]
    (cond
      (and (map? e) (contains? ns (:site e))) {:const 0 :coefs {(:site e) 1}}
      (not (dependent? e)) {:const e :coefs {}}
      (seq? e)
      (let [[op & xs] e
            parts (map #(linear % ns) xs)]
        (when (every? some? parts)
          (case op
            clojure.core/+ (sum parts)
            clojure.core/- (if (next parts)
                             (sum (cons (first parts) (map #(scale -1 %) (rest parts))))
                             (scale -1 (first parts)))
            clojure.core/* (let [dependent (filter dependent? xs)]
                             (when (= 1 (count dependent))
                               (scale (apply times (remove dependent? xs))
                                      (linear (first dependent) ns))))
            clojure.core// (let [[x & ds] xs]
                             (when (and (seq ds) (not-any? dependent? ds))
                               (let [d (apply times ds)
                                     {:keys [const coefs]} (linear x ns)]
                                 {:const (list 'clojure.core// const d)
                                  :coefs (update-vals coefs #(list 'clojure.core// % d))})))
            nil)))
      :else nil)))

(defn affine
  "[a b] with `e` = a + b·x, x the value of site `n` and a, b expressions
  not mentioning it; nil if `e` is not affine in it."
  [e n]
  (when-let [{:keys [const coefs]} (linear e #{n})]
    [const (get coefs n 0)]))

(defn- link
  "How the child's parameter `arg` depends on the prior site `n` in family
  table `table`'s slot for constructor `ctor`: {:family f} when it is `n`
  itself, {:family :normal-affine :a a :b b} for a Normal mean a + b·n."
  [prior-ctor ctor slot arg n]
  (cond
    (= n (:exact arg)) {:family (second (get-in conjugate-families [prior-ctor ctor]))}
    (and (= 'normal prior-ctor) (= 'normal ctor) (= 0 slot))
    (when-let [[a b] (some-> (:expr arg) (affine n))]
      (when-not (and (number? b) (zero? b))
        {:family :normal-affine :a a :b b}))))

(defn- conjugate-pair
  "The conjugate family the latent site `n` forms with all its children, if it
  does: every child is a constructor of the family's likelihood whose
  parameter argument is `n` itself (or, for a Normal mean, affine in `n`),
  reads `n` nowhere else, no site's existence depends on `n`, and `n`'s value
  goes nowhere else but the model's result. `:links` gives each child's
  affine link; `:given` the other sites the links read."
  [sites n]
  (let [{:keys [dist escapes]} (sites n)
        prior (:ctor dist)
        table (get conjugate-families prior)
        kids (children sites n)]
    (when (and table (seq kids) (empty? escapes))
      (let [links
            (for [k kids
                  :let [{:keys [dist control address-reads]} (sites k)
                        [slot] (get table (:ctor dist))
                        arg (when slot (nth (:args dist) slot nil))]]
              (when (and slot arg
                         (= :observed (:kind (sites k)))
                         (not (contains? control n))
                         (not (contains? address-reads n))
                         (every? (fn [[i a]] (or (= i slot) (not (contains? (:reads a) n))))
                                 (map-indexed vector (:args dist))))
                (some-> (link prior (:ctor dist) slot arg n) (assoc :child k))))
            family (cond (some nil? links) nil
                         (every? #(= :normal-mean (:family %)) links) :normal-mean
                         (every? #(#{:normal-mean :normal-affine} (:family %)) links) :normal-affine
                         (apply = (map :family links)) (:family (first links)))]
        (when family
          (cond-> {:family family
                   :children kids
                   :implemented? (contains? implemented-families family)}
            (= :normal-affine family)
            (assoc :links (into {} (for [{:keys [child a b family]} links]
                                     [child (if (= :normal-mean family) {:a 0 :b 1} {:a a :b b})]))
                   :given (into #{} (for [{:keys [a b]} links
                                          e [a b]
                                          x (tree-seq coll? seq e)
                                          :when (and (map? x) (:site x))]
                                      (:site x))))))))))

(defn- linear-gaussian-blocks
  "Sets of Normal latent sites whose joint posterior is Gaussian given the
  rest: every site's mean is linear in the set and its scale reads none of
  it, every child of the set is in it or a Normal observation of that form,
  no site's existence depends on the set, and no value of it escapes. Each
  block is a connected component, with its observations."
  [sites]
  (let [controlling (reduce set/union #{} (map :control (vals sites)))
        normal? (fn [s] (= 'normal (get-in s [:dist :ctor])))
        admissible? (fn [block n]
                      (let [{:keys [dist address-reads]} (sites n)
                            [mean sd] (:args dist)]
                        (and (normal? (sites n))
                             (some? (:expr mean))
                             (linear (:expr mean) block)
                             (empty? (set/intersection (:reads sd) block))
                             (empty? (set/intersection address-reads block)))))
        block (loop [block (into #{} (for [[n s] sites
                                           :when (and (= :latent (:kind s)) (normal? s)
                                                      (empty? (:escapes s))
                                                      (not (contains? controlling n)))]
                                       n))]
                (let [ok? (fn [n]
                            (and (admissible? block n)
                                 (every? #(or (contains? block %)
                                              (and (= :observed (:kind (sites %)))
                                                   (admissible? block %)
                                                   (empty? (set/intersection (:control (sites %)) block))))
                                         (children sites n))))
                      block' (into #{} (filter ok?) block)]
                  (if (= block block') block (recur block'))))
        observations (into #{} (for [n block c (children sites n)
                                     :when (= :observed (:kind (sites c)))]
                                 c))
        ;; connected components over latent-latent and shared-observation edges
        neighbours (fn [n] (into #{} (filter block)
                                 (concat (:reads (sites n)) (children sites n)
                                         (for [c (children sites n)
                                               :when (contains? observations c)
                                               p (:reads (sites c))]
                                           p))))]
    (loop [todo block out []]
      (if-let [n (first todo)]
        (let [component (loop [seen #{n} frontier [n]]
                          (if-let [m (first frontier)]
                            (let [new (remove seen (neighbours m))]
                              (recur (into seen new) (into (subvec frontier 1) new)))
                            seen))]
          (recur (reduce disj todo component)
                 (conj out {:latents component
                            :observations (into #{} (filter #(seq (set/intersection (:reads (sites %)) component)))
                                                observations)})))
        out))))

(defn facts
  "Facts about the model the graph `g` describes, as a vector of maps."
  [{:keys [sites loops unknown]}]
  (let [ctor-support (fn [s] (get support (get-in s [:dist :ctor])))
        latent (filter (fn [[_ s]] (= :latent (:kind s))) sites)
        controlling (reduce set/union #{} (map :control (vals sites)))]
    (vec
     (concat
      (for [[n s] latent
            :let [sup (ctor-support s)]]
        (cond-> {:fact :latent :site n :address (:address s) :support (or sup :unknown)
                 :decides-control? (contains? controlling n)}
          (:escapes s) (assoc :escapes (:escapes s))))
      (for [[n s] latent :when (= :finite (ctor-support s))]
        {:fact :finite-support :site n :address (:address s)})
      (for [[n s] latent
            :let [sup (ctor-support s)]
            :when (and (continuous sup) (not (contains? controlling n)))]
        {:fact :gradient-candidate :site n :address (:address s)})
      (for [[id l] loops :when (seq (:sites l))]
        {:fact (:kind l) :loop id :over (:bindings l) :sites (:sites l)})
      (for [[n s] latent
            :let [pair (conjugate-pair sites n)]
            :when pair]
        (assoc pair :fact :conjugate :prior n :address (:address s)))
      (for [b (linear-gaussian-blocks sites)
            :when (seq (:observations b))]
        (assoc b :fact :linear-gaussian))
      (for [[n s] latent
            :let [kids (children sites n)
                  parents (set/union (:reads s) (:control s))
                  co (reduce set/union #{} (map #(set/union (:reads (sites %)) (:control (sites %))) kids))]]
        {:fact :markov-blanket :site n
         :blanket (disj (set/union parents kids co) n)})
      (for [u unknown] (assoc u :fact :unknown))))))

(defn explain
  "A readable account of the graph `g` and its facts."
  [g]
  (let [{:keys [sites]} g
        addr #(pr-str (:address (sites %)))
        addrs #(str/join ", " (map addr (sort %)))]
    (str/join
     "\n"
     (concat
      ["Sites:"]
      (for [[_ s] (sort-by key sites)]
        (format "  %-14s %-8s %-18s reads %s%s"
                (pr-str (:address s)) (name (:kind s))
                (or (some-> s :dist :ctor str) (pr-str (get-in s [:dist :expr])))
                (if (seq (:reads s)) (addrs (:reads s)) "—")
                (if (seq (:control s)) (str "; runs if " (addrs (:control s))) "")))
      ["Facts:"]
      (for [f (facts g)
            :when (not= :latent (:fact f))]
        (case (:fact f)
          :finite-support (str "  finite support: " (addr (:site f)))
          :gradient-candidate (str "  continuous, decides no branch: " (addr (:site f)))
          :plate (str "  plate over " (pr-str (:over f)) ": " (addrs (:sites f)))
          :sequential (str "  sequential loop over " (pr-str (:over f)) ": " (addrs (:sites f)))
          :conjugate (str "  conjugate " (name (:family f)) ": " (addr (:prior f))
                          " with " (addrs (:children f))
                          (when-not (:implemented? f) " (family not in foerster.model.conjugate)"))
          :linear-gaussian (str "  linear-Gaussian block: " (addrs (:latents f))
                                " observed by " (addrs (:observations f)))
          :markov-blanket (str "  Markov blanket of " (addr (:site f)) ": "
                               (if (seq (:blanket f)) (addrs (:blanket f)) "—"))
          :unknown (str "  not analyzed (" (name (:reason f)) "): " (pr-str (:form f)))))))))
