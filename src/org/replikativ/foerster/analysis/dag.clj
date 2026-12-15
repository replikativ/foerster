(ns org.replikativ.foerster.analysis.dag
  "Identity-based passes over the expression DAG. A binding has multiple
  uses of one object. Equal forms from different calls are independent."
  (:import [java.util IdentityHashMap]))

(defn- children [x]
  (if (map? x) (mapcat identity x) x))

(defn- node? [x]
  (and (coll? x) (not (record? x)) (seq x)))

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

(defn- shared [root]
  (let [seen (IdentityHashMap.)
        repeated (IdentityHashMap.)]
    (letfn [(visit [x]
              (when (node? x)
                (if (.put seen x true)
                  (.put repeated x true)
                  (doseq [child (children x)] (visit child)))))]
      (visit root)
      repeated)))

(defn excessive-expansion?
  "Would tree emission duplicate more than limit collection nodes?
  Charge each repeated edge the size of its expanded subtree. Stop
  counting after overflow. Ordinary unshared code is free."
  [expr limit]
  (let [extra (volatile! 0)
        sizes (IdentityHashMap.)]
    (letfn [(visit [x]
              (cond
                (> @extra limit) 0
                (not (node? x)) 0
                (.containsKey sizes x)
                (let [size (.get sizes x)]
                  (vswap! extra + size)
                  size)
                :else
                (let [size (inc (reduce + 0 (map visit (children x))))]
                  (.put sizes x size)
                  size)))]
      (visit expr)
      (> @extra limit))))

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
  (let [^IdentityHashMap repeated (shared graph)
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
