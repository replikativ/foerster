(ns org.replikativ.foerster.analysis.dag
  "Identity-based passes over the expression DAG. A binding has multiple
  uses of one object. Equal forms from different calls are independent."
  (:import [java.util IdentityHashMap]))

(defn- children [x]
  (if (map? x) (mapcat identity x) x))

(defn- node? [x]
  (and (coll? x) (not (record? x)) (seq x)))

(defn- quoted? [x] (and (seq? x) (= 'quote (first x))))
(defn- branch? [x] (and (seq? x) (= 'if (first x))))

(defn fold
  "Compute a bottom-up summary for each distinct node, including nil
  summaries. The table belongs to this traversal only."
  [summarize root]
  (let [results (IdentityHashMap.)]
    (letfn [(visit [x]
              (cond
                (not (node? x)) (summarize x [])
                (.containsKey results x) (.get results x)
                :else (let [result (summarize x (mapv visit (children x)))]
                        (.put results x result)
                        result)))]
      (visit root))))

(defn- shared [root children-of]
  (let [seen (IdentityHashMap.)
        repeated (IdentityHashMap.)]
    (letfn [(visit [x]
              (when (node? x)
                (if (.put seen x true)
                  (.put repeated x true)
                  (doseq [child (children-of x)] (visit child)))))]
      (visit root)
      repeated)))

(defn- bind! [bindings ^IdentityHashMap names x form]
  (let [name (gensym "value")]
    (vswap! bindings conj name form)
    (.put names x name)
    name))

(defn- body [bindings result]
  (if (seq bindings) (list 'let* bindings result) result))

(defn literal
  "Emit a graph as data. Quote untouched subtrees. Construct only the
  paths to shared nodes, naming each shared value once in dependency order."
  [graph]
  (let [^IdentityHashMap repeated (shared graph children)
        names (IdentityHashMap.)
        bindings (volatile! [])]
    (letfn [(emit [x]
              (or (.get names x)
                  (when (node? x)
                    (let [xs (children x)
                          refs (mapv emit xs)
                          form (when (some some? refs)
                                 (let [ctor (cond (instance? clojure.lang.PersistentArrayMap x) 'clojure.core/array-map
                                                  (map? x) 'clojure.core/hash-map
                                                  (set? x) 'clojure.core/hash-set
                                                  (vector? x) 'clojure.core/vector
                                                  :else 'clojure.core/list)
                                       form (cons ctor (mapv #(or %1 (list 'quote %2)) refs xs))]
                                   (if-let [m (meta x)] (list 'clojure.core/with-meta form (list 'quote m)) form)))]
                      (if (.containsKey repeated x)
                        (bind! bindings names x (or form (list 'quote x)))
                        form)))))]
      (let [result (when-not (.isEmpty repeated) (emit graph))]
        (body @bindings (or result (list 'quote graph)))))))

(defn ordered
  "Sequence strict computations before their uses. The same expression
  objects occur in the output, so code lowers each once within a block."
  [steps expr]
  (let [prefix (if (and (seq steps) (identical? expr (:expr (peek steps)))) (pop steps) steps)]
    (if (and (some? expr) (seq prefix))
      (cons 'do (conj (mapv :expr prefix) expr))
      expr)))

(defn code
  "Lower strict operands left to right into lexical bindings when a DAG
  needs sharing. A branch can use dominating bindings, never the bindings
  of its sibling. Literals under quote are data, including their metadata."
  [expr leaf]
  (let [normalize? (not (.isEmpty ^IdentityHashMap (shared expr #(when-not (quoted? %) (children %)))))]
    (letfn [(block [root parent]
              (let [names (IdentityHashMap.)
                    lookup (fn [x] (or (.get names x) (parent x)))
                    bindings (volatile! [])]
                (letfn [(emit [x]
                          (cond
                            (not (node? x)) (leaf x)
                            (quoted? x) x
                            :else
                            (or (lookup x)
                                (let [form (cond
                                             (branch? x)
                                             (let [[_ test then else] x]
                                               (list 'if (emit test) (block then lookup) (block else lookup)))
                                             (seq? x) (cons (first x) (mapv emit (rest x)))
                                             (vector? x) (mapv emit x)
                                             (map? x) (into (empty x) (map (fn [[k v]] [(emit k) (emit v)])) x)
                                             (set? x) (into #{} (map emit) x))]
                                  (if normalize? (bind! bindings names x form) form)))))]
                  (let [result (emit root)]
                    (body @bindings result)))))]
      (block expr (constantly nil)))))

(defn first-overflow
  "First label in [label expression] pairs exceeding the per-root limit.
  The union of several roots bounds every constituent root. Reuse a visit
  table until that union grows too large, then retry just the current root
  with an empty table. Each conditional arm has its own lexical scope."
  [roots limit]
  (let [remaining (volatile! limit)]
    (letfn [(visit [^IdentityHashMap seen x]
              (cond
                (not (node? x)) true
                (.put seen x true) true
                (neg? (vswap! remaining dec)) false
                (quoted? x) true
                (branch? x)
                (and (visit seen (second x))
                     (every? #(visit (IdentityHashMap.) %) (nnext x)))
                :else (every? #(visit seen %) (children x))))]
      (loop [seen (IdentityHashMap.) pending (seq roots)]
        (when-let [[label expr] (first pending)]
          (let [fresh? (.isEmpty seen)]
            (cond
              (visit seen expr) (recur seen (next pending))
              fresh? label
              :else (do (vreset! remaining limit)
                        (recur (IdentityHashMap.) pending)))))))))
