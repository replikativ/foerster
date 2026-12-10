(ns org.replikativ.foerster.runtime.region
  "A savepoint at the entrance to an experimental verified trace region."
  (:require [org.replikativ.foerster.runtime.choice :as choice]
            [org.replikativ.foerster.tracked :as tracked]
            [org.replikativ.spindel.core :as sp]
            [org.replikativ.spindel.savepoint :as savepoint]))

(def entry-site ::entry)
(def ^:dynamic *barriers* nil)
(def ^:dynamic *seed* nil)

(defn immutable-value? [value]
  (or (nil? value)
      #?(:clj (contains? #{Long Integer Double Float Boolean clojure.lang.Keyword String} (class value))
         :cljs (or (number? value) (boolean? value) (keyword? value) (string? value)))
      (and #?(:clj (= clojure.lang.PersistentVector (class value)) :cljs (vector? value))
           (every? immutable-value? value))))

(defn permitted? [world]
  (sp/get-in-world world [::permitted?]))

(defn permit! [world permit?]
  (when (not= (boolean (permitted? world)) (boolean permit?))
    (sp/assoc-in-world! world [::permitted?] (boolean permit?))))

(defn install!
  [world address sequence policy entries]
  (sp/assoc-in-world! world [::controller]
                      {:address address :sequence sequence :policy policy :entries entries}))

(defn discard! [world]
  (when (sp/get-in-world world [::controller])
    (sp/swap-world! world dissoc ::controller)))

(defn restart-address
  "An internally recorded choice restarts at its region's entrance."
  [trace address]
  (get-in trace [:trace/entries address ::anchor] address))

(def ^:dynamic *register-terminal-task!* nil)

(defn register-terminal-task!
  "Associate the task returned from the model factory with its proof token."
  [task token]
  (when *register-terminal-task!* (*register-terminal-task!* task token))
  task)

(defn registered-root
  "Run a task factory once and return the proof belonging to its returned handle."
  [factory]
  (let [registered (atom [])
        register! (fn [task token]
                    (swap! registered #(when % (conj % [task token]))))]
    (try
      (let [root (binding [*register-terminal-task!* register!] (factory))
            tasks (first (reset-vals! registered nil))]
        [root (some (fn [[task token]] (when (identical? root task) token)) tasks)])
      (finally (reset! registered nil)))))

(defn start-tail-task!
  "Start the sole result of an inference-owned wrapper. Keep the child's
  proof in this session so replaying the wrapper can replace it."
  [factory]
  (let [world (sp/current-world)
        [task token] (registered-root factory)]
    (sp/assoc-in-world! world [::tail-root] [(savepoint/session world) token])
    task))

(defn- prefix [world]
  {:trace (sp/get-in-world world [:savepoint/trace])
   :seq (long (or (sp/get-in-world world [:savepoint/seq]) 0))
   :weight (or (sp/get-in-world world [:inference :log-weight]) 0.0)
   :barriers (or (sp/get-in-world world [:inference :barriers]) 0)})

(defn- summarize [trace]
  (reduce (fn [summary address]
            (let [{:keys [site note value]} (get (:trace/entries trace) address)]
              (cond-> summary
                (#{:inference/choose :inference/factor} site) (update :joint + (:log-prob note))
                (and (= :inference/choose site) (not (:observed? note)))
                (assoc-in [:choices address] value)
                (and (= :inference/choose site) (not (:observed? note)) (not (:constrained? note)))
                (update :latent conj address))))
          {:joint 0.0 :choices {} :latent []} (:trace/order trace)))

(defn- evaluate
  [{:keys [trace seq weight barriers summary]} world address policy entries seed build temperature]
  (let [weight (volatile! weight)
        barriers (volatile! barriers)
        order (volatile! (transient (:trace/order trace)))
        recorded (volatile! (transient (:trace/entries trace)))
        joint (some-> summary :joint volatile!)
        choices (some-> summary :choices transient volatile!)
        latent (some-> summary :latent transient volatile!)
        recorded-observation (when-not world
                               (fn [{:keys [dist value]}]
                                 (let [{:keys [note] :as decision} (choice/observed dist value temperature)]
                                   (vswap! weight + (:log-prob note))
                                   (assoc decision :note (assoc note :barrier (vswap! barriers inc))))))
        next-seq (volatile! seq)
        decide (fn [site-address payload]
                 (when (contains? @recorded site-address)
                   (throw (ex-info "Duplicate site within a compiled region" {:address site-address})))
                 (let [sequence (vswap! next-seq inc)
                       {:keys [value note]}
                       (if (and recorded-observation (:observed? payload))
                         (recorded-observation payload)
                         (let [old (get entries site-address)]
                           (when (and old (not (:observed? payload)) (not (immutable-value? (:value old))))
                             (throw (ex-info "A retained choice has an opaque value" {:address site-address})))
                           (policy {:savepoint/world world :savepoint/site :inference/choose
                                    :savepoint/address site-address :savepoint/seq sequence
                                    :savepoint/payload payload}
                                   old)))]
                   (when joint
                     (vswap! joint + (:log-prob note))
                     (when-not (:observed? note)
                       (vswap! choices assoc! site-address value)
                       (when-not (:constrained? note) (vswap! latent conj! site-address))))
                   (vswap! order conj! site-address)
                   (vswap! recorded assoc! site-address
                           {:site :inference/choose :seq sequence :payload payload
                            :value value :note note
                            :savepoint nil ::anchor address})
                   value))]
    (try
      (binding [tracked/*weight-sink* weight *barriers* barriers *seed* seed]
        (let [result (build decide)]
          (cond-> {:result result
                   :trace (assoc trace :trace/order (persistent! @order) :trace/entries (persistent! @recorded))
                   :seq @next-seq :weight @weight :barriers @barriers}
            summary (assoc :summary {:joint @joint :choices (persistent! @choices) :latent (persistent! @latent)}))))
      (catch #?(:clj Exception :cljs :default) _ nil)
      #?(:clj (catch StackOverflowError _ nil)))))

(defn execute!
  "Evaluate compiler-owned build in the current slice. A successful region
  commits its decisions and may register a verified terminal continuation."
  ([world build] (execute! world build nil))
  ([world build terminal]
   (when-let [{:keys [address sequence policy entries]} (sp/get-in-world world [::controller])]
     (sp/swap-world! world dissoc ::controller)
     (let [;; An anchor instance can restore the counter from before the marker.
           prefix (update (prefix world) :seq max sequence)
           certificate (when terminal
                         (assoc terminal :address address :prefix (assoc prefix :summary (summarize (:trace prefix)))
                                :build build))]
       (when-let [outcome (evaluate prefix world address policy entries (savepoint/seed world) build nil)]
         (sp/swap-world!
          world
          (fn [state]
            (cond-> (-> state
                        (assoc :savepoint/seq (:seq outcome) :savepoint/trace (:trace outcome))
                        (assoc-in [:inference :barriers] (:barriers outcome))
                        (assoc-in [:inference :log-weight] (:weight outcome)))
              certificate (assoc ::terminal certificate))))
         [(:result outcome)])))))

(defn attach-terminal
  "Attach local execution material only to the completed model factory's root."
  [trace token]
  (if (and (contains? trace :trace/result) (not (:trace/error trace)) (not (:trace/pending trace)))
    (let [world (:trace/world trace)
          [session child] (sp/get-in-world world [::tail-root])
          token (if (identical? session (:trace/session trace)) child token)]
      (if token
        (let [terminal (sp/get-in-world world [::terminal])]
          (cond-> (assoc trace ::root-token token)
            (identical? token (:token terminal)) (assoc ::terminal terminal)))
        trace))
    trace))

(defn shared-resources? [a b]
  (and (identical? (:trace/world a) (:trace/world b))
       (some? (::terminal a))
       (identical? (::terminal a) (::terminal b))))

(defn local-target?
  "Whether this compiled terminal owns the selected replay entrance."
  [trace origin]
  (and (some? origin) (= origin (get-in trace [::terminal :address]))))

(defn candidate-summary [trace]
  (let [[entries summary] (::summary trace)]
    (when (identical? entries (:trace/entries trace)) summary)))

(defn local-candidate
  [trace origin policy seed temperature]
  (when-let [{:keys [prefix build live?]} (::terminal trace)]
    (when (and (local-target? trace origin) (live?))
      (when-let [outcome (evaluate prefix nil origin policy (:trace/entries trace) seed build temperature)]
        (-> trace
            (merge (:trace outcome))
            (assoc :trace/result (:result outcome) ::weight (:weight outcome) ::candidate-seed seed
                   ::summary [(:trace/entries (:trace outcome)) (:summary outcome)]))))))
