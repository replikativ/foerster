(ns org.replikativ.foerster.runtime.lifetime
  "The lifetime of one inference: what cancelling it stops.

  Every root world an inference creates (a session's root, a chain's world,
  the frozen fork of the caller's world) is created through `world` or
  `fork`, which register it here. Cancelling the lifetime releases them:
  every world forked from a root goes with it (spindel's F2), the model
  runs in them stop, and a driver waiting on one of them settles with
  `::released` (savepoint ends, `async/op-of`). A root created after the
  cancellation is released at once and refused, and `check!` throws, so a
  driver stops at its next await or loop head.

  The lifetime travels in the inference's options (`::lifetime`), which a
  driver forwards to the methods it runs, so they share it. It is created
  by `canonical/with-frozen-caller`, the one entry of every public method,
  which also connects it to the cancellation of the task awaiting it
  (`async/external-of`) and finishes it when the inference ends.

  Roots are held weakly: a long inference creating many short-lived roots
  keeps none of them alive."
  (:require [is.simm.partial-cps.async :as pcps]
            [org.replikativ.foerster.runtime.execution :as execution]
            [org.replikativ.spindel.core :as spindel]
            [org.replikativ.spindel.host :as hs]
            [org.replikativ.spindel.savepoint :as sp]
            #?(:clj [org.replikativ.spindel.stores :as stores])))

(defn create
  "Create a lifetime. `release!` requests release of an admitted world when
  its owner has additional bookkeeping. Completion still joins the world."
  ([] (create nil))
  ([release!]
   (atom {:state :running :roots [] :prune 8 :admitting 0 :release! release!})))

(defn of
  "The lifetime `opts` name, or nil."
  [opts]
  (::lifetime opts))

(defn with
  "`opts` naming lifetime `l`."
  [opts l]
  (assoc opts ::lifetime l))

(defn cancelled-ex
  "The error a cancelled inference's drivers stop with: a cancellation
  (`spindel/cancelled?`) whose `:reason` is the lifetime's."
  []
  (ex-info "cancelled" {:type ::spindel/cancelled :reason ::cancelled}))

(defn released?
  "Whether `e` is spindel's error for a released world or handle."
  [e]
  (= ::spindel/released (:type (ex-data e))))

(defn- stop? [e]
  (and e (or (spindel/cancelled? e) (released? e))))

(defn stopping?
  "Whether error `e` (or one of its causes) means the inference was
  cancelled or its worlds released: never a model failure, a rejected
  proposal or a particle weight, and never retried."
  [e]
  (boolean (some stop? (take-while some? (iterate ex-cause e)))))

(defn cancelled?
  "Whether lifetime `l` was cancelled."
  [l]
  (= :cancelled (:state @l)))

(defn check!
  "Throws once the lifetime `opts` name is cancelled: a driver's loop head
  that awaits nothing in its worlds."
  [opts]
  (when-let [l (of opts)]
    (when (cancelled? l) (throw (cancelled-ex)))))

(defn- prune [roots]
  (filterv hs/deref-weak roots))

(defn- release-roots! [l refs]
  ;; Cancellation owns the roots it found, including any whose release was
  ;; requested earlier. W2 acknowledges all their runs and owned descendants.
  (let [worlds (into [] (keep hs/deref-weak) refs)
        release! (or (:release! @l) spindel/release-world!)
        remaining (atom (count worlds))
        error (atom nil)
        done! (fn []
                (let [[before _] (swap-vals! l assoc :drained? true :error @error :waiters [])]
                  (doseq [[resolve reject] (:waiters before)]
                    ;; The listener discards return values. partial-cps
                    ;; registers each bounce with the active trampoline.
                    (if-let [e @error]
                      (pcps/invoke-continuation reject e)
                      (pcps/invoke-continuation resolve nil)))))]
    (if (empty? worlds)
      (done!)
      (doseq [w worlds]
        (let [ended! #(when (zero? (swap! remaining dec)) (done!))]
          (try
            (release! w)
            (spindel/on-complete w ended!)
            (catch #?(:clj Throwable :cljs :default) e
              (compare-and-set! error nil e)
              (ended!))))))))

(defn- cancel-update! [l update-state]
  (let [[before after]
        (swap-vals! l (fn [s]
                        (let [s (update-state s)]
                          (if (and (= :cancelled (:state s)) (zero? (:admitting s))
                                   (not (:releasing? s)))
                            (assoc s :releasing? true :roots [])
                            s))))]
    (when (and (:releasing? after) (not (:releasing? before)))
      (release-roots! l (:roots before)))))

(defn with-admission
  "Run synchronous world setup while retaining the lifetime's roots. A
  cancellation request refuses new admissions and releases the roots when
  existing admissions return. Do not wait for model completion in `f`."
  [opts f]
  (if-let [l (of opts)]
    (do
      (swap! l (fn [s]
                 (when (= :cancelled (:state s)) (throw (cancelled-ex)))
                 (update s :admitting inc)))
      (try (f)
           (finally (cancel-update! l #(update % :admitting dec)))))
    (f)))

(defn own!
  "Registers a root with the lifetime. A cancelled lifetime refuses the
  root and requests its release. Roots allocated by world and fork register
  inside an admission, so cancellation also waits for their completion."
  [opts w]
  (when-let [l (of opts)]
    (let [[before _]
          (swap-vals! l (fn [{:keys [state roots releasing?] :as s}]
                          (if (or (= :finished state) releasing?)
                            s
                            (let [roots (conj roots (hs/weak w))]
                              (if (> (count roots) (:prune s))
                                (let [roots (prune roots)]
                                  (assoc s :roots roots :prune (max 8 (* 2 (count roots)))))
                                (assoc s :roots roots))))))]
      (when (= :cancelled (:state before))
        (when (:releasing? before) ((or (:release! before) spindel/release-world!) w))
        (throw (cancelled-ex)))))
  w)

(defn- make-owned [opts allocate]
  (with-admission opts #(own! opts (allocate))))

(defn world
  "Creates a root world inside the lifetime's admission. An `:executor` is
  the JVM's: JS schedules a world's work itself, so it is dropped there."
  [opts world-opts]
  (let [world-opts #?(:clj world-opts :cljs (not-empty (dissoc world-opts :executor)))]
    (make-owned opts #(if world-opts
                        (spindel/world (cond-> world-opts
                                         (:executor world-opts) (update :executor execution/world-executor)))
                        (spindel/world)))))

(defn check-fork-options!
  "Host forks copy Spindel-managed state using the source world's snapshot
  behavior and executor. Refuse overrides the host fork cannot apply."
  [{:keys [world-opts] :as opts}]
  (when (and (some? world-opts) (not (map? world-opts)))
    (throw (ex-info "A host fork requires :world-opts to be a map without overrides"
                    {:type :org.replikativ.foerster.core/unsupported-fork-options
                     :options [:world-opts]})))
  (when (seq world-opts)
    (throw (ex-info (str "A host fork does not support :world-opts keys " (vec (keys world-opts)))
                    {:type :org.replikativ.foerster.core/unsupported-fork-options
                     :options (vec (keys world-opts))})))
  (when (contains? opts :executor)
    (throw (ex-info "A host fork inherits its source world's executor; :executor is for fresh JVM roots"
                    {:type :org.replikativ.foerster.core/unsupported-fork-options
                     :options [:executor]}))))

(defn fork
  "Creates a host fork of Spindel-managed state inside the lifetime's admission.
  If `source` has external stores (`org.replikativ.spindel.stores`), the fork
  answers for the branches made in it and below it: they are removed once it
  has completed, so a run that is dropped keeps none until inference ends."
  [opts source]
  (check-fork-options! opts)
  (make-owned opts #(if #?(:clj (stores/holder source) :cljs false)
                      #?(:clj (stores/fork! source) :cljs nil)
                      (spindel/fork! source))))

(defn release-op
  "Releases a world and resolves once its runs and owned worlds have completed."
  [w]
  (fn [resolve reject]
    ((sp/off-world
      (fn [_]
        (try
          (spindel/release-world! w)
          (spindel/on-complete w #(pcps/invoke-continuation resolve nil))
          (catch #?(:clj Throwable :cljs :default) e (reject e)))))
     nil)))

(defn open-session!
  "Opens a savepoint session. Release the newly allocated root if setup fails."
  [root owned? opts]
  (try (sp/open! root opts)
       (catch #?(:clj Throwable :cljs :default) e
         (when owned? (spindel/release-world! root))
         (throw e))))

(defn close-session-op
  "Closes a session, then releases and joins its root when owned by this driver."
  [session owned-root]
  (let [close (sp/close-op session)]
    (if-not owned-root
      close
      (let [release (release-op owned-root)]
        (fn [resolve reject]
          (close (fn [_] (release resolve reject))
                 (fn [e] (release (fn [_] (reject e)) (fn [_] (reject e))))))))))

(defn cancel!
  "Cancels lifetime `l`: releases every root it holds. Once only; does
  nothing after the inference finished. Admitted world setup finishes before
  the roots are released."
  [l]
  (cancel-update! l #(if (= :running (:state %)) (assoc % :state :cancelled) %))
  nil)

(defn finish!
  "Finish the lifetime without subscribing to cancelled roots."
  [l]
  (swap! l (fn [s] (if (= :running (:state s)) (assoc s :state :finished :roots []) s)))
  nil)

(defn finish-op
  "The top-level driver's terminal operation. On normal completion its roots
  pass to the driver or result. On cancellation wait for their W2 acknowledgements."
  [l]
  (fn [resolve reject]
    (finish! l)
    (if (cancelled? l)
      (let [[before _] (swap-vals! l #(if (:drained? %) % (update % :waiters (fnil conj []) [resolve reject])))]
        (when (:drained? before)
          (if-let [error (:error before)] (reject error) (resolve nil))))
      (resolve nil))))

(defn released-end?
  "Whether a savepoint layer's terminal `event` is the end of a world its
  owner released (`::released` at the abandoned site): the inference was
  cancelled, unlike a particle its own driver abandoned."
  [event]
  (released? (:savepoint/payload event)))

(defn carry
  "`to` (options a driver builds for a method it runs) naming the lifetime
  `from` names, if any."
  [to from]
  (if-let [l (of from)] (with to l) to))
