(ns org.replikativ.foerster.runtime.region
  "A terminal trace region of an inference-owned task."
  (:require [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.random :as random]
            [org.replikativ.foerster.proposal :as proposal]
            [org.replikativ.foerster.runtime.choice :as choice]
            [org.replikativ.spindel.core :as sp]
            [org.replikativ.spindel.impl.engine :as engine]
            [org.replikativ.spindel.savepoint :as savepoint])
  #?(:cljs (:require-macros [org.replikativ.spindel.core :as sp])))

(def entry-site ::entry)
(def ^:dynamic *register-task* nil)

(defn model-task
  "Register the compiler token against the exact task created by a model."
  [task token]
  (when *register-task*
    (swap! *register-task* #(if (:settled? %) % (update % :tasks conj [task token]))))
  task)

(defn- settle! [registration]
  (let [[previous _] (swap-vals! registration (constantly {:settled? true}))]
    (doseq [resume (:waiters previous)]
      (resume nil))))

(defn authorized-task [factory]
  (let [registration (atom {:tasks [] :waiters []})]
    (try
      (let [root (binding [*register-task* registration] (factory))
            token (some (fn [[task token]] (when (identical? root task) token)) (:tasks @registration))]
        (when token
          (let [world (sp/current-world)]
            (sp/assoc-in-world! world [::authorization] [(savepoint/session world) token])))
        root)
      (finally (settle! registration)))))

(defn- scalar? [value]
  (or (nil? value)
      #?(:clj (let [c (class value)]
                (or (identical? c Long) (identical? c Integer) (identical? c Double)
                    (identical? c Float) (identical? c Boolean)
                    (identical? c clojure.lang.Keyword) (identical? c String)))
         :cljs (or (number? value) (boolean? value) (keyword? value) (string? value)))))

(defn- inert-vector? [value]
  (and #?(:clj (identical? clojure.lang.PersistentVector (class value)) :cljs (vector? value))
       (nil? (meta value))))

(defn inert?
  "Values that may cross into a speculative region. Persistent vectors must
  contain inert values and are checked without realizing user sequences."
  [value]
  (or (scalar? value)
      (and (inert-vector? value)
           (or (every? scalar? value)
               (loop [pending (list (seq value))]
                 (if-let [[items & more] (seq pending)]
                   (if items
                     (let [item (first items)
                           more (cons (next items) more)]
                       (cond (scalar? item) (recur more)
                             (inert-vector? item) (recur (cons (seq item) more))
                             :else false))
                     (recur more))
                   true))))))

(defn- descriptor [world]
  (let [[session token] (sp/get-in-world world [::authorization])]
    (when (and token (identical? session (savepoint/session world))) token)))

(defn eligible? [token captures]
  (let [world (sp/current-world)]
    (and (or (identical? token (descriptor world))
             (and *register-task* (not (:settled? @*register-task*))))
         (every? inert? captures))))

(defn authorized? [trace] (some? (::authorization trace)))

(defn configure! [world trace enabled?]
  ;; An upstream anchor may predate the factory's registration of the task.
  ;; Only a replay in the same session inherits that root's authorization.
  (let [session (savepoint/session world)
        token (when (and enabled? (identical? session (:trace/session trace)))
                (::authorization trace))]
    (when-not (identical? token (descriptor world))
      (sp/assoc-in-world! world [::authorization] (when token [session token])))))

(defn- enter! [world token address sequence options old]
  (let [session (savepoint/session world)
        inherited (::terminal old)
        same-entrance? (and (identical? token (:token inherited))
                            (identical? session (:trace/session old))
                            (= address (:address inherited)))]
    (when (and token (identical? token (descriptor world))
               (empty? (sp/get-in-world world [:inference :interventions])))
      (sp/assoc-in-world! world [::controller]
                          [address sequence options
                           (select-keys old (cond-> [:trace/order :trace/entries]
                                              same-entrance? (conj ::calls)))]))))

(defn entry-decision
  "Finish a region entrance after the factory has identified its root. A
  fast task can reach the marker before the factory returns its handle."
  [sp options old decision]
  (let [[token registration] (:savepoint/payload sp)
        finish (fn []
                 (enter! (:savepoint/world sp) token (:savepoint/address sp) (:savepoint/seq sp) options old)
                 decision)]
    (if (and registration (not (:settled? @registration)))
      (fn [resolve reject]
        (let [resume (savepoint/off-world
                      (fn [_]
                        (try (resolve (finish))
                             (catch #?(:clj Throwable :cljs :default) e (reject e)))))
              [previous _] (swap-vals! registration #(if (:settled? %) % (update % :waiters conj resume)))]
          (when (:settled? previous) (resume nil))))
      (finish))))

(defn- inert-choice-map? [m]
  (or (nil? m)
      (and #?(:clj (or (identical? clojure.lang.PersistentArrayMap (class m))
                       (identical? clojure.lang.PersistentHashMap (class m)))
              :cljs (or (instance? cljs.core/PersistentArrayMap m)
                        (instance? cljs.core/PersistentHashMap m)))
           (every? (fn [[id value]] (and (inert? id) (inert? value))) m))))

(defn policy-supported? [options]
  (and (every? #{:init? :keep? :constraints :out-of-support ::choice/forced ::choice/walk} (keys options))
       (or (nil? (::choice/walk options))
           (let [[id p] (::choice/walk options)]
             (and (inert? id) (proposal/scalar-walk? p) (scalar? (:step-size p)))))
       (inert-choice-map? (:constraints options))
       (inert-choice-map? (::choice/forced options))))

(defn- discrete-law? [law]
  (and (instance? #?(:clj org.replikativ.foerster.dist.Discrete :cljs dist/Discrete) law)
       (double? (:total law))
       (inert-vector? (:weights law))
       (every? double? (:weights law))))

(defn- supported-law? [law]
  ;; Trust exact compiler-supported distribution records; a user protocol
  ;; implementation may perform effects in its sampler or scoring function.
  (and (nil? (meta law))
       (or (and (instance? #?(:clj org.replikativ.foerster.dist.Normal :cljs dist/Normal) law)
                (scalar? (:mu law)) (scalar? (:sigma law)))
           (and (or (instance? #?(:clj org.replikativ.foerster.dist.Flip :cljs dist/Flip) law)
                    (instance? #?(:clj org.replikativ.foerster.dist.Bernoulli :cljs dist/Bernoulli) law))
                (scalar? (:p law)))
           (and (instance? #?(:clj org.replikativ.foerster.dist.Binomial :cljs dist/Binomial) law)
                (scalar? (:n law)) (scalar? (:p law)))
           (discrete-law? law))))

(defn- refuse! []
  (throw (ex-info "Region cannot evaluate this occurrence locally" {:type ::refused})))

(defn- same-scalar? [a b]
  ;; Preserve numeric type and signed zero in the retained pointwise trace.
  #?(:clj (and (identical? (class a) (class b))
               (cond (double? a) (== (Double/doubleToRawLongBits a) (Double/doubleToRawLongBits b))
                     (float? a) (== (Float/floatToRawIntBits a) (Float/floatToRawIntBits b))
                     :else (= a b)))
     :cljs (js/Object.is a b)))

(defn- same-inputs? [previous current same?]
  (let [n (count current)]
    (and (= n (count previous))
         (loop [i 0]
           (or (= i n)
               (and (same? (nth previous i) (nth current i))
                    (recur (inc i))))))))

(defn- same-law? [a b]
  ;; Reuse keeps the entire record in both the payload and the note.
  ;; Both records must contain only the fields compared below. Counting
  ;; avoids inspecting arbitrary extension values or invoking their equality.
  (and (identical? (type a) (type b))
       (cond
         (instance? #?(:clj org.replikativ.foerster.dist.Normal :cljs dist/Normal) a)
         (and (= 2 (count a) (count b))
              (same-scalar? (:mu a) (:mu b)) (same-scalar? (:sigma a) (:sigma b)))

         (instance? #?(:clj org.replikativ.foerster.dist.Discrete :cljs dist/Discrete) a)
         (and (= 2 (count a) (count b))
              (discrete-law? b) (same-scalar? (:total a) (:total b))
              (same-inputs? (:weights a) (:weights b) same-scalar?))

         (instance? #?(:clj org.replikativ.foerster.dist.Binomial :cljs dist/Binomial) a)
         (and (= 2 (count a) (count b))
              (same-scalar? (:n a) (:n b)) (same-scalar? (:p a) (:p b)))

         :else ; Flip and Bernoulli
         (and (= 1 (count a) (count b)) (same-scalar? (:p a) (:p b))))))

(defn- same-capture? [a b]
  (or (identical? a b)
      (and (scalar? a) (scalar? b) (same-scalar? a b))))

(defn- reusable-input? [x]
  (or (scalar? x) (inert-vector? x) (supported-law? x)))

(defn- memo-value? [value]
  (or (inert? value) (supported-law? value)))

(defn- argument-key [args]
  ;; Compare vectors and laws by identity on a hit without hashing their contents.
  (let [n (count args)]
    (loop [i 0, k args]
      (if (= i n)
        k
        (let [x (nth args i)]
          (cond
            (scalar? x) (recur (inc i) k)
            (or (inert-vector? x) (supported-law? x)) (recur (inc i) (assoc k i nil))))))))

(defn- reusable-observation? [entry law value site index sequence address]
  (let [note (:note entry)]
    (and (= address (::restart entry))
         (= sequence (:seq entry))
         (= site (get-in entry [:payload :site]))
         (:observed? note)
         (= index (:barrier note))
         (scalar? value)
         (same-scalar? value (:value entry))
         (same-law? law (:dist note)))))

(defn- prefix [state sequence]
  (let [{:trace/keys [entries order] :as trace} (:savepoint/trace state)]
    {:trace trace
     :seq (max sequence (get state :savepoint/seq 0))
     :weight (or (get-in state [:inference :log-weight]) 0.0)
     :barriers (or (get-in state [:inference :barriers]) 0)
     :summary
     (reduce (fn [acc id]
               (let [{:keys [site note value]} (get entries id)
                     choice? (= :inference/choose site)
                     sample? (and choice? (not (:observed? note)))]
                 (cond-> acc
                   (or choice? (= :inference/factor site))
                   (update :joint + (:log-prob note))
                   sample? (assoc-in [:choices id] value)
                   (and sample? (not (:constrained? note))) (update :latents conj id))))
             {:joint 0.0 :choices {} :latents []}
             order)}))

(def ^:private library-draw dist/draw)

(defn- evaluate [{:keys [trace weight barriers summary] initial-sequence :seq} {:keys [address build ready? path reuse?]}
                 options {:trace/keys [entries order] previous-calls ::calls} seed]
  ;; Replaced scoring and sampling functions must run in the ordinary task.
  (when (and (some? seed) (ready?)
             (identical? library-draw dist/draw) (choice/standard-scoring?))
    (let [old entries
          old-order order
          calls (when reuse? (volatile! (transient {})))
          reused (when reuse? (volatile! 0))
          sequence (volatile! initial-sequence)
          barrier (volatile! barriers)
          weight (volatile! weight)
          joint (volatile! (:joint summary))
          choices (volatile! (transient (:choices summary)))
          latents (volatile! (transient (:latents summary)))
          order (volatile! (transient (:trace/order trace)))
          entries (volatile! (transient (:trace/entries trace)))
          decide (fn [site observed? law value id init]
                   ;; False IDs are implicit in Spindel. Let the ordinary
                   ;; continuation allocate the actual occurrence for them.
                   (when-not (and id (inert? id) (supported-law? law) (inert? value) (inert? init)
                                  (or observed? (dist/standard-draw-density? law)))
                     (refuse!))
                   (let [id (if (seq path) (savepoint/address id {:path path}) id)
                         old-entry (get old id)
                         _ (when (or (contains? @entries id)
                                     (and (not observed?) old-entry (not (inert? (:value old-entry)))))
                             (refuse!))
                         index (if observed? (vswap! barrier inc) @barrier)
                         sequence (vswap! sequence inc)
                         reusable? (and observed?
                                        (reusable-observation? old-entry law value site index sequence address))]
                     (vswap! order conj! id)
                     (if reusable?
                       (let [score (get-in old-entry [:note :log-prob])]
                         (vswap! weight + score)
                         (vswap! joint + score)
                         (vswap! entries assoc! id old-entry)
                         value)
                       (let [{v :value note :note w :weight}
                             (choice/plain law id observed? value {:init init} options old-entry
                                           (if-let [[target walk] (::choice/walk options)]
                                             (when (and (not observed?) (= id target))
                                               (random/with-stream* seed id
                                                 #(proposal/decision walk {:dist law :old (:value old-entry)})))
                                             (choice/forced options id))
                                           #(random/with-stream* seed id (fn [] (dist/draw %))))
                             _ (when-not (inert? v) (refuse!))
                             payload {:dist law :observed? observed? :value value :site site
                                      :options (cond-> {} (some? init) (assoc :init init))}]
                         (when (some? w) (vswap! weight + w))
                         (vswap! joint + (:log-prob note))
                         (when-not observed?
                           (vswap! choices assoc! id v)
                           (when-not (:constrained? note) (vswap! latents conj! id)))
                         (vswap! entries assoc! id
                                 {:site :inference/choose :seq sequence
                                  :payload payload :value v :note (assoc note :barrier index)
                                  :savepoint nil ::restart address})
                         v))))
          copy-observation! (when reuse?
                              (fn [id]
                                (when (contains? @entries id) (refuse!))
                                (let [{:keys [seq note] :as entry} (get old id)
                                      position (vswap! sequence inc)
                                      index (vswap! barrier inc)
                                      score (:log-prob note)]
                                  (when-not (:observed? note) (refuse!))
                                  (vswap! entries assoc! id
                                          (if (and (= position seq) (= index (:barrier note)))
                                            entry
                                            (assoc entry :seq position :note (assoc note :barrier index))))
                                  (vswap! order conj! id)
                                  (vswap! weight + score)
                                  (vswap! joint + score))))
          memo (when reuse?
                 (fn [site args captures run]
                   (if-let [arguments (when (every? reusable-input? captures) (argument-key args))]
                     (let [key [site arguments]
                           start (count @order)
                           barrier-start @barrier
                           previous (get previous-calls key)
                           hit? (and previous
                                     (same-inputs? (:args previous) args same-capture?)
                                     (same-inputs? (:captures previous) captures same-capture?))
                           result (if hit?
                                    (do (loop [i (:start previous)]
                                          (when (< i (:end previous))
                                            (copy-observation! (nth old-order i))
                                            (recur (inc i))))
                                        (vswap! reused + (- (:end previous) (:start previous)))
                                        (:result previous))
                                    (run))
                           end (count @order)]
                       ;; A barrier at every position certifies an observed span.
                       ;; Offsets point into this run's order, so a cache entry
                       ;; does not retain the previous accepted trace.
                       (when (and (< start end) (= (- end start) (- @barrier barrier-start))
                                  (inert? result)
                                  (or hit? (and (every? memo-value? args) (every? memo-value? captures))))
                         (vswap! calls assoc! key {:start start :end end :args args
                                                   :captures captures :result result}))
                       result)
                     (run))))]
      (try
        (let [result (build decide memo)]
          (when-not (or (inert? result) (and (inert-choice-map? result) (nil? (meta result)))) (refuse!))
          {:result result :seq @sequence :weight @weight :barriers @barrier
           :calls (when reuse? (persistent! @calls)) :reused (if reuse? @reused 0)
           :summary {:joint @joint :choices (persistent! @choices) :latents (persistent! @latents)}
           :trace (assoc trace :trace/order (persistent! @order) :trace/entries (persistent! @entries))})
        (catch #?(:clj Exception :cljs :default) _ nil)
        #?(:clj (catch StackOverflowError _ nil))))))

(defn- apply-outcome [state {:keys [trace seq weight barriers calls]}]
  (-> state
      (assoc :savepoint/trace trace :savepoint/seq seq ::calls calls)
      (assoc-in [:inference :log-weight] weight)
      (assoc-in [:inference :barriers] barriers)))

(sp/defeffect begin [[token] ctx]
  (savepoint/publish-op entry-site [token *register-task*] (savepoint/address nil ctx)))

(sp/defeffect run-region [[build ready? isolated? reuse?] ctx]
  (let [world (sp/current-world)
        state (sp/world-state world)
        [address sequence options old] (::controller state)]
    [:value
     (when sequence
       (let [plan (when isolated?
                    {:address address :build build :ready? ready? :path (:path ctx) :reuse? reuse?
                     :token (descriptor world)
                     :prefix (prefix state sequence)})]
         (if-let [outcome (when plan (evaluate (:prefix plan) plan options old (savepoint/seed world)))]
           (do (sp/swap-world! world #(assoc (apply-outcome (dissoc % ::controller) outcome)
                                             ::terminal plan))
               [(:result outcome)])
           (do (sp/swap-world! world dissoc ::controller) nil))))]))

(defn attach [trace]
  (if-let [world (when (contains? trace :trace/result) (:trace/world trace))]
    (if-let [token (descriptor world)]
      (let [plan (sp/get-in-world world [::terminal])]
        (cond-> (assoc trace ::authorization token)
          (identical? token (:token plan))
          (assoc ::terminal plan ::state-seed (savepoint/seed world)
                 ::calls (sp/get-in-world world [::calls]))))
      trace)
    trace))

(defn restart [trace address]
  (get-in trace [:trace/entries address ::restart] address))

(defn same-basis? [left right]
  (and (some? (::terminal left))
       (identical? (::terminal left) (::terminal right))
       (identical? (:trace/world left) (:trace/world right))))

(defn candidate [old from options seed]
  (when-let [plan (::terminal old)]
    (when (and (= from (:address plan)) (policy-supported? options))
      (when-let [outcome (evaluate (:prefix plan) plan options old seed)]
        (-> old
            (merge (:trace outcome))
            (assoc :trace/result (:result outcome) ::calls (:calls outcome)
                   ::pending-outcome outcome ::seed seed))))))

(defn suffix-start
  "First choice of a pending detached replay from the same terminal entrance."
  [old candidate from]
  (when (and (same-basis? old candidate) (::pending-outcome candidate)
             (= from (get-in old [::terminal :address])))
    (count (get-in old [::terminal :prefix :trace :trace/order]))))

(defn walk-ratio
  "Score a symmetric walk on a fixed suffix without building proposal maps.
  Require the same sequence of observed and latent sites, one symmetric
  proposal, and retained values everywhere else. Sum each suffix in trace
  order from the target as ordinary replay does. Otherwise decline and let
  the general MH ratio account for redraws, births, deaths and selection."
  [old candidate target]
  (when (and (same-basis? old candidate) (::pending-outcome candidate))
    (let [order (:trace/order old)
          n (count order)
          prior (:trace/entries old)
          entries (:trace/entries candidate)
          start (count (get-in old [::terminal :prefix :trace :trace/order]))]
      (when (= order (:trace/order candidate))
        (loop [i start, moving? false, before 0.0, after 0.0]
          (if (= i n)
            (when moving? (- after before))
            (let [id (nth order i)
                  a (:note (get prior id))
                  b (:note (get entries id))
                  here? (= id target)
                  scoring? (or moving? here?)]
              (when (and (= (:observed? a) (:observed? b))
                         (not (or (:constrained? a) (:constrained? b)))
                         (if here? (:symmetric? b) (or (:observed? b) (:kept? b))))
                (recur (inc i) scoring?
                       (if scoring? (+ before (double (:log-prob a))) before)
                       (if scoring? (+ after (double (:log-prob b))) after))))))))))

(defn accept!
  "Publish the accepted candidate's trace into the chain-owned world. The
  candidate shared its immutable basis with the previous chain state."
  [trace]
  (if-let [outcome (::pending-outcome trace)]
    (let [seed (::seed trace)]
      (sp/swap-world! (:trace/world trace) #(assoc (apply-outcome % outcome) :savepoint/seed seed))
      (-> trace
          (assoc ::state-seed seed)
          (dissoc ::pending-outcome ::seed ::attempt)))
    trace))

(defn next-attempt [trace]
  (when (engine/released? (:trace/world trace))
    (throw (engine/released-ex)))
  (update trace ::attempt (fnil inc 0)))

(defn attempt [trace] (::attempt trace))
(defn state-seed [trace] (::state-seed trace))
(defn pending-seed [trace] (::seed trace))
(defn pending-weight [trace] (get-in trace [::pending-outcome :weight]))
(defn pending-summary [trace] (get-in trace [::pending-outcome :summary]))
(defn ^:no-doc reused-observations [trace] (get-in trace [::pending-outcome :reused] 0))
(defn terminal? [trace] (some? (::terminal trace)))
