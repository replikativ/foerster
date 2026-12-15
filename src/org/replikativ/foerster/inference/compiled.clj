(ns org.replikativ.foerster.inference.compiled
  "A model whose structure is static given its data, compiled to plain
  functions of its latent values, and inference on them without worlds,
  savepoints or continuations.

  `compile-model` reads the model's instance graph (`analysis/instance`):
  every site with a concrete address, a distribution written over constants
  and the latent sites before it, and no site whose existence depends on a
  value. It returns its latent addresses, a log density of a double array
  of their values (the sum of every site's log density, as a run of the
  model would score it) and a draw from the prior. `rmh` runs `:rmh`'s
  moves (one latent drawn uniformly, a Gaussian step of `:step-size`) on
  that density: each move evaluates the density once, as Gen's dynamic MH
  re-runs its program once, but as compiled code.

  Each observation can prepare a scorer from its first actual law via
  dist/PreparedObservation. The scorer belongs to this instance. Each
  evaluation still constructs and validates the law and scores the full
  density, including normalization constants.

  A model that does not qualify is refused with the reasons, so a caller
  can fall back to the general path.

  Scope: inspectable applications or explicit compilation, on the JVM
  only, for models whose latents are all continuous, and single-site
  random-walk MH only, with a fixed `:step-size` and the whole density
  evaluated per move (no incremental density). Positive and interval
  latents step in their own coordinates, a proposal outside the support
  being rejected, where the general path's block moves adapt scales in
  unconstrained coordinates. The chains are tasks of the run's executor."
  (:require [clojure.set :as set]
            [org.replikativ.foerster.analysis.dag :as dag]
            [org.replikativ.foerster.runtime.choice :as choice]
            [org.replikativ.foerster.runtime.lifetime :as lt]
            [org.replikativ.foerster.runtime.execution :as execution]
            [org.replikativ.foerster.analysis :as analysis]
            [org.replikativ.foerster.moves.kernel :as kernel]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.foerster.random :as random]
            [org.replikativ.spindel.savepoint :as sp]))

(defn- symbolic-address? [a]
  (some symbol? (tree-seq coll? seq a)))

(defn- dist-expr
  "Reconstruct a site's distribution or the analyzed weight of a factor."
  [s]
  (let [{:keys [ctor args]} (:dist s)]
    (if ctor
      (when (every? #(contains? % :expr) args)
        (when (every? some? (map :expr args))
          (cons (symbol "org.replikativ.foerster.dist" (name ctor)) (map :expr args))))
      (:expr (first args)))))

;; A limit on operand computations, not on the number of sites in a plate.
(def ^:private expression-budget 512)

(defn refusals
  "Why the instance graph `g` cannot be compiled: a vector of reasons, empty
  when it can."
  [{:keys [sites loops unknown result] ::analysis/keys [steps]}]
  (let [rows (mapv (fn [[n s]] [n s (dist-expr s)]) (sort-by key sites))
        overflow (dag/first-overflow (cons [:result (:expr result)]
                                           (map (fn [[n _ expr]] [n expr]) rows))
                                     expression-budget)]
    (vec
     (concat
      ;; Strict instructions need a scoring term to anchor their order.
      (when (and (empty? sites) (seq steps)) [{:reason :no-scoring-site}])
      (when (nil? result) [{:reason :unknown-result}])
      (when (= overflow :result)
        [{:reason :expression-budget :output :result}])
      ;; A symbolic loop body describes dependencies, never a single execution.
      (for [[id loop-info] loops :when (not (:unrolled loop-info))]
        {:reason :unresolved-loop :loop id})
      (for [[address n] (frequencies (keep (fn [[_ s]] (when-not (:structural? s) (:address s))) sites))
            :when (> n 1)]
        {:reason :duplicate-address :address address})
      (for [[n s expr] rows
            reason [(when (symbolic-address? (:address s)) :symbolic-address)
                    (when (seq (:control s)) :value-dependent-structure)
                    (when (seq (:path s)) :unknown-test)
                    (when (= overflow n) :expression-budget)
                    (when (nil? expr)
                      (if (= :factor (:kind s)) :unknown-factor :unknown-distribution))
                    (when (and (= :observed (:kind s)) (not (contains? (:observed s) :value))) :unknown-observation)
                    (when (and (= :latent (:kind s))
                               (not (get-in s [:dist :continuous?]))
                               (not (#{:real :interval :positive :unit-interval}
                                     (get analysis/support (get-in s [:dist :ctor])))))
                      :not-continuous)]
            :when reason]
        {:reason reason :site n :address (:address s)})
      (map (fn [u] {:reason :unknown :what (:reason u)}) unknown)))))

(defrecord ^:private LatentRead [site])

(defn- code
  "`e` as code reading latent site n from `x` at its index in `index`."
  [e index x]
  (dag/code e (fn [f] (if (instance? LatentRead f)
                        (list 'clojure.core/aget x (index (:site f)))
                        f))))

(defn- prepare-site [{:keys [kind observed]}]
  (when (= kind :observed)
    (choice/prepare-observation (:value observed))))

(defn- pointwise-step [out sites terms indices]
  (let [total (fn [slot kinds]
                `(aset ~out ~slot
                       (double (+ (aget ~out ~slot)
                                  ~@(for [i indices :when (kinds (:kind (val (sites i))))]
                                      `(aget ~out ~(+ i 2)))))))]
    `(do
       ~@(for [i indices] `(aset ~out ~(+ 2 i) (double ~(terms i))))
       ~(total 0 #{:latent})
       ~(total 1 #{:observed :factor})
       ~out)))

(defn- ordered-terms
  "The full score must execute every strict instruction, even those only
  used in the returned value. Prior and diagnostic projections select
  only their dependencies. Schedule in source order before chunking."
  [instructions sites terms complete?]
  (if (and (seq instructions) (seq sites))
    (let [needed (when-not complete? (reduce set/union #{} (keep (comp ::analysis/required val) sites)))]
      (loop [pending (if complete? instructions (filter #(needed (:id %)) instructions))
             i 0 out terms]
        (cond
          (empty? pending) out
          (= i (count sites))
          ;; Save the last score before the strict tail and return it once.
          ;; DAG lowering gives the two uses of this term one local.
          (let [last-term (peek out)]
            (conj (pop out) (dag/ordered (into [{:expr last-term}] pending) last-term)))
          :else
          (let [[now later] (split-with #(<= (:at %) (key (sites i))) pending)]
            (recur later (inc i) (if (seq now) (update out i #(dag/ordered (vec now) %)) out))))))
    terms))

(defn- method-chunks
  "Bound both site count and scheduled work. Split only between sites.
  A single expression has already passed the per-root eligibility check."
  [terms]
  (letfn [(split [indices]
            (if (and (next indices)
                     (dag/first-overflow [[:chunk (mapv terms indices)]] 640))
              (let [[l r] (split-at (quot (count indices) 2) indices)]
                (concat (split l) (split r)))
              [indices]))]
    (mapcat split (partition-all 128 (range (count terms))))))

(defn- draw-form [x index runtime draws]
  (let [x (with-meta x {:tag 'doubles})
        chunks (method-chunks draws)
        names (mapv (fn [_] (gensym "draw")) chunks)
        body (fn [indices] (code (cons 'do (conj (mapv draws indices) x)) index x))
        bindings (vec (mapcat (fn [name indices] [name `(fn [~x ~@runtime] ~(body indices))])
                              names chunks))]
    `(let ~bindings
       (fn [~@runtime]
         (let [~x (double-array ~(count index))]
           ~@(map (fn [name] `(~name ~x ~@runtime)) names)
           ~x)))))

(defn- score-form [x sites terms index pointwise? runtime]
  ;; Split unrolled plates into methods to leave room under the JVM's 64 KiB
  ;; bytecode limit. Carry the running sum across boundaries, never a sum of
  ;; partial sums. Lower each chunk together so its terms can share locals.
  (let [dimension (count index)
        x (with-meta x {:tag 'doubles})
        out (with-meta (gensym "scores") {:tag 'doubles})
        acc (if pointwise? out (gensym "joint"))
        step (fn [indices]
               (if pointwise?
                 (pointwise-step out sites terms indices)
                 `(+ ~acc ~@(map terms indices))))
        chunks (method-chunks terms)
        names (mapv (fn [_] (gensym "part")) chunks)
        bindings (vec (mapcat (fn [name indices] [name `(fn [~x ~acc ~@runtime] ~(code (step indices) index x))])
                              names chunks))
        body (if pointwise?
               `(fn [~x ~out ~@runtime]
                  (when (or (identical? ~x ~out)
                            (not= (alength ~x) ~dimension)
                            (not= (alength ~out) ~(+ 2 (count sites))))
                    (throw (ex-info "Expected distinct latent and score buffers of the compiled sizes"
                                    {:dimension ~dimension :size ~(+ 2 (count sites))})))
                  (aset ~out 0 0.0)
                  (aset ~out 1 0.0)
                  ~@(map (fn [name] `(~name ~x ~out ~@runtime)) names)
                  ~out)
               `(fn [~x ~@runtime] ~(reduce (fn [sum name] `(~name ~x ~sum ~@runtime)) 0.0 names)))]
    `(let ~bindings ~body)))

(defn ^:no-doc automatic-graph
  ([model args] (automatic-graph model args 0))
  ([model args runtime-count]
   (analysis/automatic-instance model args ->LatentRead runtime-count)))

(defn ^:no-doc real-line? [sites]
  (every? #(= :real (analysis/support (get-in % [:dist :ctor] (:ctor %))))
          (filter #(= :latent (:kind %)) sites)))

(defn ^:no-doc describe
  "Capabilities available after static eligibility checks. Materialize
  only the scoring functions requested by the algorithm."
  [g]
  (let [sites (vals (:sites g))
        dimension (count (filter #(= :latent (:kind %)) sites))]
    (if (zero? dimension)
      {:reasons [{:reason :no-latents}]}
      {:dimension dimension
       :observations (count (filter #(= :observed (:kind %)) sites))
       :provides (cond-> #{:draw :result :log-density :score! :diagnostics}
                   (real-line? sites) (conj :real-line))})))

(defn- score-row [observations ^doubles out]
  (reduce-kv (fn [row j address] (assoc row address (aget out (+ 2 j))))
             {} observations))

(defn- observation-reader [addresses observations score!]
  ;; Allocate scratch per request. The posterior retains the scorer and
  ;; addresses, never a chain, a task, or a draws-by-observations cache.
  (fn [particles]
    (let [x (double-array (count addresses))
          out (double-array (+ 2 (count observations)))]
      (mapv (fn [[particle _]]
              (dotimes [j (count addresses)]
                (aset x j (double (m/site-value particle (addresses j)))))
              (score! x out)
              (score-row observations out))
            particles))))

(defn- not-static [why cause]
  (ex-info "The model's structure is not static given its data"
           {:type ::not-static :refusals why} cause))

(defn- emit-graph [model args mode g]
  (let [sites (vec (sort-by key (:sites g)))
        latents (vec (keep (fn [[n s]] (when (= :latent (:kind s)) n)) sites))
        addresses (mapv #(:address ((:sites g) %)) latents)
        index (zipmap latents (range))
        x (gensym "x")
        ;; Capture a single table. One closed-over local per observation
        ;; exceeds the JVM method parameter limit on modest plates.
        prepared (with-meta (gensym "prepared") {:tag 'objects})
        scorers (object-array (map (comp prepare-site val) sites))
        term (fn [slot [n s]]
               (case (:kind s)
                 :factor (dist-expr s)
                 :latent `(dist/logpdf ~(dist-expr s) (aget ~x ~(index n)))
                 :observed (let [law (dist-expr s)]
                             (if (aget scorers slot)
                               `((aget ~prepared ~slot) ~law)
                               `(dist/logpdf ~law '~(:value (:observed s)))))))
        ns (the-ns (:ns (::analysis/source (meta model))))
        {:keys [params]} (::analysis/source (meta model))
        inputs (gensym "inputs")
        runtime (when (= mode :conditional) (take 1 params))
        bind (vec (mapcat (fn [p i] [p `(nth ~inputs ~i)]) (drop (count runtime) params) (range)))
        terms (mapv term (range) sites)
        schedule (partial ordered-terms (::analysis/steps g))
        scorer (fn [rows terms pointwise? complete?]
                 (let [score (score-form x rows (schedule rows terms complete?) index pointwise? runtime)]
                   `(fn [~inputs ~prepared] (let ~bind ~score))))
        slots (fn [kind] (keep-indexed (fn [i [_ s]] (when (= kind (:kind s)) i)) sites))
        observed (when (#{:deferred :conditional} mode) (slots :observed))
        draw (delay
               (let [rows (mapv sites (slots :latent))
                     draws (mapv (fn [[n s]]
                                   `(aset ~x ~(index n) (double (dist/draw ~(dist-expr s))))) rows)
                     body (draw-form x index runtime (schedule rows draws false))]
                 `(fn [~inputs] (let ~bind ~body))))
        result (delay (let [{:keys [value expr]} (:result g)]
                        (if expr
                          `(fn [~inputs] (let ~bind (fn [~(with-meta x {:tag 'doubles})] ~(code expr index x))))
                          `(fn [~'_] (fn [~'_] '~value)))))
        compile (fn [form & extra] (apply (binding [*ns* ns] (eval form)) (vec args) extra))]
    (cond-> {:addresses addresses}
      (seq observed)
      (assoc :pointwise
             (let [rows (mapv sites observed)
                   names (mapv (comp :address val) rows)
                   ;; Terms keep their slots in the same prepared table.
                   score! (compile (scorer rows (mapv terms observed) true false) scorers)]
               (if (= mode :conditional)
                 (fn [theta input]
                   (let [out (double-array (+ 2 (count names)))]
                     (score! theta out input)
                     (score-row names out)))
                 {:score (observation-reader addresses names score!)
                  :observed (into {} (map (fn [[_ s]] [(:address s) (get-in s [:observed :value])])) rows)})))
      (= mode :conditional)
      (assoc :sample (compile @draw)
             :sample-log-density (let [indices (slots :latent)]
                                   (compile (scorer (mapv sites indices) (mapv terms indices) false false) scorers)))
      (= mode :pointwise)
      (assoc :score! (compile (scorer sites terms true true) scorers)
             :size (+ 2 (count sites))
             :sites (mapv (fn [[_ s]]
                            (assoc (select-keys s [:address :kind :observed])
                                   :ctor (get-in s [:dist :ctor]))) sites))
      (not= mode :pointwise) (assoc :log-density (compile (scorer sites terms false true) scorers))
      (not (#{:density :conditional} mode)) (assoc :draw (compile @draw) :result (compile @result)))))

(defn ^:no-doc prepare-graph
  "Check the graph once. Capture exactly the checked immutable instance in
  the builder. Emission creates fresh observation caches on every call."
  [model args g]
  (let [why (refusals g)]
    (if (seq why)
      {:reasons why}
      {::emit (fn [mode] (emit-graph model args mode g))})))

(defn ^:no-doc compile-graph [model args mode g]
  (let [{::keys [emit] :keys [reasons]} (prepare-graph model args g)]
    (if emit (emit mode) (throw (not-static reasons nil)))))

(defn- compile-instance [model args mode]
  (let [graph (try
                (analysis/instance-with-site-ref model args ->LatentRead)
                (catch clojure.lang.ExceptionInfo e
                  (let [{:keys [type reason]} (ex-data e)]
                    (if (= ::analysis/trace-required type)
                      (throw (not-static [{:reason reason}] e))
                      (throw e)))))]
    (compile-graph model args mode graph)))

(defn compile-pointwise
  "Compile the same static instance as compile-model with :score! in place
  of :log-density. Call (score! x out) with distinct double arrays, x in
  :addresses order and out of length :size. It returns out with log prior,
  log likelihood (including factors), then the full log score for each
  entry in :sites in execution order. Grouping may change rounding compared
  with the joint. Use private scratch per evaluation and discard its contents
  if scoring throws. The compiled functions never retain the buffers."
  [model & args]
  (compile-instance model args :pointwise))

(defn compile-density
  "Compile the static log joint alone. The score takes a double array in
  :addresses order. It neither samples nor reconstructs the model result.
  The same static eligibility checks apply as for compile-model."
  [model & args]
  (compile-instance model args :density))

(defn compile-model
  "The model applied to `args` compiled: {:addresses [a …] :log-density
  (fn [^doubles x]) :draw (fn [] ^doubles x)}, latent values in the order of
  :addresses. Throws ::not-static with the `refusals` when it cannot be."
  [model & args]
  (compile-instance model args :model))

(defn- pointwise-joint ^double [^doubles scores]
  ;; Sum in model order, as the scalar compiler does. Adding the two
  ;; grouped totals can change a borderline Metropolis decision.
  (loop [i 2 total 0.0]
    (if (= i (alength scores))
      total
      (recur (inc i) (+ total (aget scores i))))))

(defn ^:no-doc trace-writer [addresses sites]
  (let [observations (into [] (keep-indexed (fn [i {:keys [kind address observed]}]
                                              (when (= :observed kind)
                                                [(+ i 2) address (:value observed)]))) sites)
        ids (into addresses (map second) observations)]
    (when (and sites (not= (count ids) (count (set ids))))
      (throw (ex-info "Pointwise traces require distinct latent and observation addresses"
                      {:type ::duplicate-address})))
    (fn [x ^doubles scores]
      (reduce (fn [trace [i address value]]
                (assoc trace address {:value value :observed? true :log-prob (aget scores i)}))
              (zipmap addresses (map (fn [v] {:value v}) x))
              observations))))

(defn rmh
  "Random-walk MH on a compiled model (`compile-model`), as `foerster.core`'s
  `:rmh`: `:chains` chains (default 4) of `:iterations` moves, each moving
  one latent drawn uniformly by a Gaussian step of `:step-size` (default
  0.1); every state after the first `:burn` moves is kept. Each chain draws
  from a stream of its own, seeded from `:seed` (else from the process
  generator, in order), so its draws do not depend on where it runs. The
  chains are tasks of `:executor` (spread over its threads, as the other
  chain drivers'), or of a two-thread pool of the run's own. Resolves, as a
  CPS operation, an EmpiricalMeasure of the model's results with
  `:chain-lengths`; compile-model retains latent values only. With
  compile-pointwise, traces also contain observed values and log probabilities
  for diagnostics/loo and diagnostics/waic. Factors affect acceptance but
  are not observations. Retention costs one entry per observation per draw."
  [{:keys [addresses log-density draw result score! size sites pointwise]}
   {:keys [iterations burn step-size chains seed executor] :or {burn 0 chains 4 step-size 0.1} :as opts}]
  (fn [resolve reject]
    (try
      (kernel/validate-rmh-chain! iterations chains burn step-size)
      (let [k (count addresses)
            _ (when (zero? k)
                (throw (ex-info "Compiled RMH needs at least one latent" {:type ::no-latents})))
            trace (trace-writer addresses sites)
            evaluate (if score!
                       (fn [x out] (pointwise-joint (score! x out)))
                       (fn [x _] (log-density x)))
            seeds (if seed
                    (mapv #(sp/derive-seed seed ::chain %) (range chains))
                    (vec (repeatedly chains random/fresh-seed)))
            chain (fn []
                    (let [^doubles x (draw)
                          initial (when score! (double-array size))
                          lp0 (double (evaluate x initial))]
                      (when (= ##-Inf lp0)
                        (throw (ex-info "The initial state of the chain has zero density"
                                        {:type :org.replikativ.foerster.core/impossible-initial-state})))
                      (loop [i 0 lp lp0 out (transient [])
                             current initial scratch (when score! (double-array size))]
                        (if (= i iterations)
                          (persistent! out)
                          ;; no worlds to release: a cancelled inference
                          ;; stops its chains here
                          (let [_ (when (zero? (bit-and i 1023)) (lt/check! opts))
                                j (int (* k (random/uniform01)))
                                old (aget x j)
                                _ (aset x j (+ old (* step-size (dist/draw (dist/normal 0.0 1.0)))))
                                lp' (double (evaluate x scratch))
                                accept? (and (== lp' lp') (< (Math/log (random/uniform01)) (- lp' lp)))
                                lp (if accept? lp' (do (aset x j old) lp))
                                kept (if accept? scratch current)
                                out (if (>= i burn)
                                      (conj! out [(m/sample-particle (result x) (trace x kept)) 0.0])
                                      out)]
                            (recur (inc i) lp out kept (if accept? current scratch)))))))
            own-executor (when-not executor (java.util.concurrent.Executors/newFixedThreadPool 2))
            executor (or executor own-executor)
            results (object-array chains)
            failed (atom false)
            ;; every chain, and the fan-out itself: the run's own pool is
            ;; shut down only once nothing can dispatch to it any more
            pending (atom (inc chains))
            done! (fn []
                    (when (zero? (swap! pending dec))
                      (when own-executor (.shutdown ^java.util.concurrent.ExecutorService own-executor))
                      (when-not @failed
                        (let [chains (vec results)
                              posterior (assoc (m/markov-measure (into [] cat chains))
                                               :chain-lengths (mapv count chains))]
                          (resolve (cond-> posterior pointwise (m/with-pointwise pointwise)))))))
            fail! (fn [t]
                    ;; the first failure is the run's error; the chains not
                    ;; yet started are skipped
                    (when (compare-and-set! failed false true) (reject t)))]
        (try
          (execution/spread! executor chains
                             (fn [i]
                               (try
                                 (when-not @failed
                                   (aset results i (random/with-stream* (nth seeds i) ::rmh chain)))
                                 (catch Throwable t (fail! t))
                                 (finally (done!)))))
          (catch Throwable t (fail! t))
          (finally (done!))))
      (catch Throwable t (reject t)))))
