(ns org.replikativ.foerster.tracked
  "Tracked regions: choices recorded in computations, moved by re-running
  the computations that hold them.

  A task publishes a savepoint at every sample site, so that particle
  methods can resample the future. A *tracked region* is the other mode,
  for a fixed-structure segment that MCMC moves site by site: its sites
  publish nothing. Each site is decided by the world's controller, the
  policy the inference runs with (installed by the driver at the region's
  start: `foerster.runtime.trace/run`, its replays, SMC), the same decision
  a published site gets; it is recorded in the world's trace and returns
  its value. A move re-runs only the computations that hold its targets
  (`foerster.runtime.trace/reexecute`). This namespace is the macros' one
  home, in both runtimes.

    (tracked-model [w (sample (dist/beta 1 1) :id :w)]        ; savepoints
      (let [zs (keyed [i (range n) :key identity]             ; one frame per key
                 (let [z (sample (dist/flip w) :id [:z i])]   ; tracked
                   (observe (dist/normal (if z 1.0 -1.0) 1.0) (nth data i) :id [:y i])
                   z))]
        [w (count (filter true? zs))]))

  `tracked` (in a task body) publishes the anchored savepoint `::tracked`,
  then creates one computation, the root, keeps it observed and awaits it.
  `tracked-model` is a task whose result is that root's value, which a
  move recomputes; only its traces take cheap moves, other models replay.
  `keyed` (in the root or in an item) creates one computation per key, as
  `spindel.incremental/for-keyed` does.

  The root and every item is a *frame*: its body runs inside a lexical
  finally region (spec §2 re-entrant sites), so every re-run starts from
  the body and adopts its creations (§5.2). A frame therefore records all
  of its sites on every run, which keeps structural addresses stable and
  lets the frame retract the sites it no longer reaches.

  Restrictions: a frame's body may run any number of times, and a frame
  that is not re-run keeps its recorded notes. It must read only its
  captures, the computations it awaits, the signals it tracks and world
  state that is frozen during inference, and write no world state, atoms
  or signals. Captures are compared by identity (`identical?`, scalars by
  value): build per-item values inside the item, not in the root. Sites
  inside a plain `spin` or task within a tracked region are refused, as
  are `:stream` sites, barrier factors and policies that decide
  asynchronously. A tracked region is one SMC step: its observations are
  not barriers."
  (:require [org.replikativ.spindel.core :as spindel]
            [org.replikativ.spindel.savepoint :as sp]
            [org.replikativ.spindel.incremental.interval :as iv]
            [org.replikativ.spindel.incremental.deltaable :as deltaable]
            [org.replikativ.foerster.random :as random]
            [org.replikativ.foerster.dist :as dist])
  #?(:cljs (:require-macros [org.replikativ.foerster.tracked])))

(def tracked-site
  "The site of the savepoint a tracked region publishes before its root."
  ::tracked)

(def ledger-path
  "Where a world keeps its tracked regions' bookkeeping."
  [:inference ::keyed])

(def ^:dynamic *weight-sink*
  "A volatile collecting what a policy adds to the weight while it decides a
  tracked site (`foerster.runtime.trace/add-weight!`), or nil."
  nil)

(defonce ^{:doc "When true, a cheap move refuses (`::not-repeat-safe`) if re-running the
  region changed the model's part of world state: a body that is not
  repeat-safe. A debug check, on in the tests."}
  check-repeat-safety
  (atom false))

(def ^:private legacy-cache-key :org.replikativ.foerster.runtime.trace/legacy-cache)

(defn- empty-trace [] {:trace/entries {} :trace/order []})

(defn- finite? [x]
  (and (number? x)
       #?(:clj (not (Double/isInfinite (double x))) :cljs (js/isFinite x))
       #?(:clj (not (Double/isNaN (double x))) :cljs true)))

(defn- neg-inf? [x] (and (number? x) (== x ##-Inf)))

(defn ledger
  "The tracked-region bookkeeping of world `w`."
  [w]
  (spindel/get-in-world w ledger-path))

;; =============================================================================
;; The controller
;; =============================================================================

(defn install-controller!
  "Make `controller` ({:policy p :old-entries e}) decide the tracked sites
  of world `w`. Installed where the `::tracked` savepoint is decided, so
  every driver brings its own policy; `:old-entries` are the entries of the
  trace a replay or move rewrites (`:keep?` reads them)."
  [w controller]
  (spindel/assoc-in-world! w (conj ledger-path :controller) controller))

;; =============================================================================
;; Mode of a site
;; =============================================================================

(defn site-mode
  "`:tracked` for a site in a frame, `:task` otherwise; refuses a site in a
  computation or task that a frame created but that is not a frame itself:
  nothing would re-run it, retract its sites or restart it."
  [w ctx]
  (let [frames (spindel/get-in-world w (conj ledger-path :frames))]
    (if (empty? frames)
      :task
      (let [f (:frame ctx)]
        (cond
          (contains? frames f) :tracked
          (loop [p f]
            (when (seq p)
              (let [p (pop p)]
                (or (contains? frames p) (recur p)))))
          (throw (ex-info "A site inside a tracked region must be in its root or a keyed item, not in a spin or task they create"
                          {:type ::site-under-tracked :frame f}))
          :else :task)))))

;; =============================================================================
;; Recording
;; =============================================================================

(defn- retract-in
  "`state` without the tracked entry at `a`: its contribution leaves at the
  next delivery."
  [state a]
  (let [old (get-in state [:savepoint/trace :trace/entries a])]
    (if-not old
      state
      (-> state
          (update-in ledger-path
                     (fn [l]
                       (cond-> (update l :changed (fnil conj #{}) a)
                         (not (contains? (:pending l) a)) (assoc-in [:pending a] (::contrib old)))))
          (update-in [:savepoint/trace :trace/entries] dissoc a)
          (update-in [:savepoint/trace :trace/order] (fn [o] (into [] (remove #(= a %)) o)))
          (update :inference dissoc legacy-cache-key)))))

(defn- record-in
  [state f r a entry]
  (let [trace (or (:savepoint/trace state) (empty-trace))
        entries (:trace/entries trace)
        old (get entries a)
        inference (:inference state)
        l (::keyed inference)
        frames (:frames l)
        frame (get frames f)
        owned (:owned frame)]
    (when old
      (when-not (contains? old ::frame)
        (throw (ex-info "Duplicate site address: a tracked site and a published site share it"
                        {:type ::duplicate-address :address a})))
      (when (and (= f (::frame old)) (= r (::run old)))
        (throw (ex-info "Duplicate site address in one computation"
                        {:type ::duplicate-address :address a}))))
    (let [g (::frame old)
          contested? (and old (not= f g) (contains? (:owned (get frames g)) a))
          l (cond-> (update l :changed (fnil conj #{}) a)
              (not (contains? owned a))
              (assoc :frames (assoc frames f (assoc frame :owned (conj (or owned #{}) a))))
              contested? (update-in [:contested a] (fnil conj #{}) f g)
              (not (contains? (:pending l) a)) (assoc-in [:pending a] (if old (::contrib old) ::absent)))
          trace (cond-> (assoc trace :trace/entries (assoc entries a entry))
                  (nil? old) (update :trace/order conj a))]
      (assoc state
             :savepoint/trace trace
             :inference (assoc (dissoc inference legacy-cache-key) ::keyed l)))))

(defn- site-map [w site address payload]
  {:savepoint/world w :savepoint/site site :savepoint/address address
   :savepoint/payload payload ::tracked? true})

(defn no-controller-ex
  "The refusal of a tracked region by an inference that decides savepoints
  itself (it installs no controller for the region's sites)."
  ([] (no-controller-ex nil))
  ([address]
   (ex-info "This inference decides savepoints itself and cannot run a tracked region"
            {:type ::no-controller :address address})))

(defn tracked-op
  "The op of a tracked site at `address`: decided by the world's controller
  (or, outside inference, by `forward`, a thunk returning [decision
  contribution]), recorded, and its value returned. What the decision adds
  to the weight is captured as the entry's contribution; it reaches the
  weight when the region delivers (`apply-batch!`)."
  [ctx site address payload forward]
  (let [w (spindel/current-world)
        controller (spindel/get-in-world w (conj ledger-path :controller))
        sp (site-map w site address payload)
        [decision contribution]
        (cond
          controller
          (let [sink (volatile! 0.0)
                d (binding [*weight-sink* sink]
                    ((:policy controller) sp (get (:old-entries controller) address)))]
            (when-not (map? d)
              (throw (ex-info "A tracked site needs a policy that decides synchronously"
                              {:type ::async-policy-in-tracked :address address})))
            [d @sink])

          (sp/handled? w site)
          (throw (no-controller-ex address))

          :else (forward))]
    (spindel/swap-world! w record-in (:frame ctx) (:run ctx) address
                         {:site site :payload payload :value (:value decision) :note (:note decision)
                          :savepoint nil ::frame (:frame ctx) ::run (:run ctx) ::contrib contribution})
    [:value (:value decision)]))

(defn barrier-ex
  "The refusal of an SMC parking point (a `:stream` site, a barrier factor)
  inside a tracked region."
  [address]
  (ex-info "A tracked region has no barriers: :stream sites and barrier factors belong in the task"
           {:type ::barrier-in-tracked :address address}))

(defn forward-choose
  "[decision contribution] of a tracked choose site outside inference: an
  intervention's value, an observation scored, or a draw from the site's
  stream (repeat-safe in a seeded world)."
  [w source options address]
  (let [interventions (spindel/get-in-world w [:inference :interventions])]
    (cond
      (contains? interventions address)
      [{:value (get interventions address)
        :note {:dist source :log-prob 0.0 :intervened? true :constrained? true}} 0.0]

      (contains? options :observe)
      (let [v (:observe options) lp (dist/logpdf source v)]
        [{:value v :note {:dist source :log-prob lp :log-lik lp :observed? true}} lp])

      :else
      (let [v (random/in-world-stream w address #(dist/draw source))
            lp (dist/logpdf source v)]
        [{:value v :note {:dist source :log-prob lp :log-proposal lp}} 0.0]))))

;; =============================================================================
;; Delivery: the weight batch
;; =============================================================================

(defn- contribution-delta
  "Sum each changed site's new contribution and subtract its previous one."
  [changed entries pending]
  (loop [addresses (seq changed) fin 0.0 ninf 0]
    (if addresses
      (let [a (first addresses)
            now (::contrib (get entries a))
            before (get pending a)
            added-inf? (neg-inf? now)
            removed-inf? (neg-inf? before)
            fin (if (and (some? now) (not added-inf?)) (+ fin (double now)) fin)
            fin (if (and (some? before) (not= ::absent before) (not removed-inf?))
                  (- fin (double before))
                  fin)]
        (recur (next addresses) fin (+ ninf (if added-inf? 1 0) (if removed-inf? -1 0))))
      {:fin fin :ninf ninf})))

(defn- frames-owning [l a fs]
  (filter #(contains? (get-in l [:frames % :owned]) a) fs))

(defn apply-batch!
  "Apply the tracked entries changed since the last delivery to the world's
  weight, once: Σ (contribution now − contribution before) over them, with
  −∞ terms counted apart from the finite sum, so nothing is ever subtracted
  from −∞. The weight continues from the value this ledger last wrote, or
  from the world's weight when something else (SMC) overwrote it. Refuses
  an address two live frames record. Returns the changed addresses."
  [w]
  (let [out (volatile! nil)]
    (spindel/swap-world!
     w
     (fn [st]
       (let [l (get-in st ledger-path)
             entries (get-in st [:savepoint/trace :trace/entries])]
         (doseq [[a fs] (:contested l)]
           (when (< 1 (count (frames-owning l a fs)))
             (throw (ex-info "Duplicate site address in two computations of a tracked region"
                             {:type ::duplicate-address :address a}))))
         (let [{:keys [fin ninf]} (contribution-delta (:changed l) entries (:pending l))
               lw (get-in st [:inference :log-weight] 0.0)
               {written :written sf :fin sn :ninf} (:weight l)
               [base-fin base-ninf stuck?] (cond
                                             (and (some? written) (== lw written)) [sf sn false]
                                             (finite? lw) [lw 0 false]
                                             :else [lw 0 true])
               fin' (+ base-fin fin)
               ninf' (max 0 (+ base-ninf ninf))
               lw' (cond stuck? lw (pos? ninf') ##-Inf :else fin')]
           (vreset! out (or (:changed l) #{}))
           (-> st
               (assoc-in [:inference :log-weight] lw')
               (update-in ledger-path assoc
                          :weight {:written lw' :fin fin' :ninf ninf'}
                          :pending {} :changed #{} :contested {}))))))
    @out))

(defn user-state
  "The part of world state that belongs to the model, not to inference."
  [state]
  (into {} (remove (fn [[k _]]
                     (or (= :inference k)
                         (and (keyword? k) (contains? #{"savepoint" "random"} (namespace k))))))
        state))

(defn same-user-state?
  "Whether the model's part of `state` equals the `snapshot`, key by key.
  Forked state holds copies, so values are compared by equality."
  [snapshot state]
  (let [now (user-state state)]
    (and (= (count snapshot) (count now))
         (every? (fn [[k v]] (= v (get now k ::missing))) snapshot))))

(defn settle!
  "After a delivery: what the eligibility of a cheap move compares against."
  [w]
  (spindel/swap-world! w (fn [st]
                           (update-in st ledger-path assoc
                                      :delivered? true
                                      :end-n (count (get-in st [:savepoint/trace :trace/order]))
                                      :user (user-state st)))))

(defn delivered!
  "Called by `tracked` in the task once the root delivered `v`."
  [v]
  (let [w (spindel/current-world)]
    (apply-batch! w)
    (settle! w)
    v))

(defn begin-cheap
  "The ledger of a fork about to take a cheap move under `move`."
  [l move old-entries]
  (-> l
      (assoc :controller {:policy move :old-entries old-entries}
             :cheap? true :aborted false
             :pending {} :changed #{} :contested {})
      (update :depth (fnil inc 0))))

;; =============================================================================
;; Frames: effects
;; =============================================================================

(defn enter-frame
  "Prologue of a frame body (a registered effect)."
  [& _] (throw (ex-info "enter-frame outside a body" {})))

(defn exit-frame
  "Epilogue of a frame body (a registered effect)."
  [& _] (throw (ex-info "exit-frame outside a body" {})))

(defn items
  "The items `keyed` iterates, as a vector: the current value of an interval
  or collection, with a deltaable collection read through its value."
  [coll]
  (let [v (iv/get-new coll)]
    (vec (if (deltaable/deltaable? v) @v v))))

(defn children
  "A `keyed` form's report of the items it created (a registered effect)."
  [& _] (throw (ex-info "children outside a body" {})))

(defn begin-tracked
  "`tracked`'s registration of its root (a registered effect)."
  [& _] (throw (ex-info "begin-tracked outside a body" {})))

(defn frame-finally
  "The finally clause of a frame: nothing to do. The region it closes makes
  every dep edge of the frame non-re-entrant (spec §2), so a re-run starts
  from the body."
  [] nil)

(defn frame-ref
  "The world-ref of frame `f`'s computation in ledger `l`: the region's root,
  or the item its parent's `keyed` form created last (refreshed whenever the
  form re-creates its items), or nil."
  [l f]
  (let [id (get-in l [:frames f :id])]
    (if (= ::root id)
      (:root l)
      (when id (get-in l [:children [(pop f) (nth id 0)] :refs (nth id 1)])))))

(defn- structure-changed
  "A frame's run reached a different set of keyed items than its last one.
  A cheap move gives up (it is replayed); anywhere else it is an error, as
  phase 1 does not retract the items' entries."
  [l why]
  (if (:cheap? l)
    (assoc l :aborted true)
    (throw (ex-info "A tracked region changed its keyed structure outside a move"
                    {:type ::tracked-structure-changed :why why}))))

(defn- enter-frame-op [[fid] ctx]
  (let [w (spindel/current-world)
        f (:frame ctx)]
    (spindel/swap-world!
     w update-in ledger-path
     (fn [l]
       (let [l (update-in l [:runs (if (= ::root fid) :root :item)] (fnil inc 0))]
         (if (contains? (:frames l) f)
           l
           (let [id (if (= ::root fid)
                      ::root
                      (let [[_ ks n] (peek f)] [fid [(peek ks) n]]))
                 l (assoc-in l [:frames f] {:id id :owned #{}})]
             (when-not (frame-ref l f)
               (throw (ex-info "keyed belongs inside a tracked region" {:type ::keyed-outside-tracked})))
             l)))))
    [:value nil]))

(defn- exit-frame-op [[v] ctx]
  (let [w (spindel/current-world)
        f (:frame ctx) r (:run ctx)]
    (spindel/swap-world!
     w (fn [st]
         (let [owned (get-in st (into ledger-path [:frames f :owned]))
               entries (get-in st [:savepoint/trace :trace/entries])
               st (reduce (fn [st a]
                            (let [e (get entries a)]
                              (cond
                                ;; recorded by this run: kept
                                (and e (= f (::frame e)) (= r (::run e))) st
                                ;; ours but not reached by this run: retracted
                                (and e (= f (::frame e)))
                                (-> st (update-in (into ledger-path [:frames f :owned]) disj a) (retract-in a))
                                ;; held by another frame now: no longer ours
                                :else (update-in st (into ledger-path [:frames f :owned]) disj a))))
                          st owned)]
           (update-in st ledger-path
                      (fn [l]
                        ;; a keyed form of this frame that this run did not
                        ;; reach leaves its items' entries behind (phase 1)
                        (let [l (if (some (fn [fid] (not= r (get-in l [:children [f fid] :run])))
                                          (get-in l [:forms-of f]))
                                  (structure-changed l :keyed-form-not-reached)
                                  l)]
                          (assoc-in l [:frames f :last-run] r)))))))
    [:value v]))

(defn- children-op [[fid ks hs] ctx]
  (let [w (spindel/current-world)
        p (:frame ctx) r (:run ctx)
        l (ledger w)
        entry (get-in l [:children [p fid]])]
    (when-not (contains? (:frames l) p)
      (throw (ex-info "keyed belongs inside a tracked region" {:type ::keyed-outside-tracked})))
    (when (= r (:run entry))
      (throw (ex-info "A keyed form runs at most once per run of its frame"
                      {:type ::keyed-form-repeated})))
    (if (and (= ks (:ks entry))
             ;; the form ran in the frame's last completed run: its items
             ;; were adopted, the refs are theirs
             (= (:run entry) (get-in l [:frames p :last-run])))
      (spindel/swap-world! w assoc-in (into ledger-path [:children [p fid] :run]) r)
      (let [refs (loop [i 0 counts {} refs (transient {})]
                   (if (< i (count ks))
                     (let [k (nth ks i) n (get counts k 0)]
                       (recur (inc i) (assoc counts k (inc n))
                              (assoc! refs [k n] (spindel/world-ref (nth hs i)))))
                     (persistent! refs)))]
        (spindel/swap-world! w update-in ledger-path
                             (fn [l]
                               (cond-> (-> l
                                           (assoc-in [:children [p fid]] {:ks ks :refs refs :run r})
                                           (update-in [:forms-of p] (fnil conj #{}) fid))
                            ;; phase 1: a changed key set is not retracted
                                 (and entry (not= ks (:ks entry))) (structure-changed :key-set-changed))))))
    [:value nil]))

(defn- begin-tracked-op [[h tail?] ctx]
  (let [w (spindel/current-world)]
    (when (not= :task (site-mode w ctx))
      (throw (ex-info "A tracked region is created in a task body, not inside another"
                      {:type ::nested-tracked})))
    ;; the root's ref first: observing it may run it
    (spindel/swap-world! w update-in ledger-path
                         (fn [l]
                           (-> l
                               (update :tracked (fnil inc 0))
                               (assoc :root (spindel/world-ref h) :tail? (boolean tail?) :delivered? false
                                      :pending {} :changed #{} :contested {}))))
    ;; kept hot (demanded) for as long as its world lives: a move's fork
    ;; inherits the observation, and releasing a world (a trace's, at its
    ;; release) ends it (T21)
    (spindel/observe! h (fn [_ _]))
    [:value nil]))

(def ^:private handlers
  {'enter-frame enter-frame-op
   'exit-frame exit-frame-op
   'children children-op
   'begin-tracked begin-tracked-op})

(doseq [[n h] handlers]
  (spindel/register-effect! (symbol "org.replikativ.foerster.tracked" (name n)) h))

;; =============================================================================
;; Macros
;; =============================================================================

#?(:clj
   (defmacro frame-body
     "A frame: `body` between its prologue and epilogue, inside a finally
     region that makes every re-run start from the body."
     [fid & body]
     `(try
        (enter-frame ~fid)
        (let [v# (do ~@body)]
          (exit-frame v#))
        (finally (frame-finally)))))

#?(:clj
   (defmacro tracked-with
     "`tracked`; `tail?` states that the task returns the root's value."
     [tail? & body]
     `(do (sp/savepoint ::tracked nil)
          (let [h# (spindel/spin (frame-body ::root ~@body))]
            (begin-tracked h# ~tail?)
            (delivered! (spindel/await h#))))))

#?(:clj
   (defmacro tracked
     "In a task body: a tracked region, one computation (the root) whose
     sites are recorded, not published (see the namespace doc). Its value is
     the root's. Only `tracked-model` gives traces cheap moves."
     [& body]
     `(tracked-with false ~@body)))

#?(:clj
   (defmacro tracked-model
     "A task `(let [bindings…] (tracked body…))` whose result is the tracked
     region's: the model shape whose traces take cheap moves. `bindings`
     are task code (their sites publish savepoints)."
     [bindings & body]
     `(spindel/task (let ~bindings (tracked-with true ~@body)))))

#?(:clj
   (defmacro keyed
     "`(keyed [x coll :key key-fn] body…)` in a tracked region: the results of
     `body` for each item of `coll` (a collection or an interval), in order,
     each a computation (a frame) created under its key. A later run of the
     enclosing frame adopts them by key and re-runs one only when its
     captures changed (compared by identity). The key is not captured."
     [[x coll & opts] & body]
     (let [{kf :key} (apply hash-map opts)
           _ (when-not kf
               (throw (ex-info "keyed needs :key: (keyed [x coll :key key-fn] body...)" {:form &form})))
           fid (hash [(str *ns*) (:line (meta &form)) (:column (meta &form))])
           xs (gensym "xs") ks (gensym "ks") hs (gensym "hs") item (gensym "item") k (gensym "k")]
       `(let [~xs (items ~coll)
              ~ks (mapv ~kf ~xs)
              ~hs (mapv (fn [~item ~k]
                          (spindel/with-key ~k
                            ~(with-meta `(spindel/spin (frame-body ~fid (let [~x ~item] ~@body))) (meta &form))))
                        ~xs ~ks)]
          (children ~fid ~ks ~hs)
          (spindel/await-all ~hs)))))
