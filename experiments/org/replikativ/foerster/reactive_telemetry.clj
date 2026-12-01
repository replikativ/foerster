(ns org.replikativ.foerster.reactive-telemetry
  "A reviewed fixed-shape telemetry fixture; not automatic update admission."
  (:require [clojure.string :as str]
            [org.replikativ.foerster.dist :as d]
            [org.replikativ.foerster.inference.scmc :as scmc]
            [org.replikativ.spindel.incremental.interval :as iv]
            [org.replikativ.spindel.core :as spindel :refer [spin track]])
  (:import [java.util.concurrent LinkedBlockingQueue TimeUnit]))

(def ^:dynamic *calls* nil)
(def scorer-id :binomial-logistic-v1)
(def batch-size 15)
(defn sigmoid [x] (/ 1.0 (+ 1.0 (Math/exp (- x)))))
(defn softplus [x] (+ (max x 0.0) (Math/log1p (Math/exp (- (Math/abs (double x)))))))
(defn log-choose [n k]
  (reduce + 0.0 (map #(Math/log (/ (double (- (inc n) %)) %)) (range 1 (inc k)))))
(defn log-lik [[a b] {:keys [load requests failures]}]
  (when *calls* (vswap! *calls* inc))
  (let [eta (+ a (* b load))]
    (+ (log-choose requests failures) (* failures eta) (- (* requests (softplus eta))))))
(defn log-prior [[a b]]
  (+ (d/logpdf (d/normal -2.0 1.5) a) (d/logpdf (d/normal 0.0 1.5) b)))
(def model {:prior-sample #(vector (d/draw (d/normal -2.0 1.5)) (d/draw (d/normal 0.0 1.5)))
            :prior-log-density log-prior :log-lik log-lik})

(defn observations
  ([] (observations 20261030))
  ([seed]
   (let [rng (java.util.Random. seed)]
     (mapv (fn [i]
             (let [load (/ (+ (cond (< i 60) -10 (< i 180) -5 :else 0) (.nextInt rng 11)) 10.0)
                   p (sigmoid (+ -2.0 (* 2.0 load)))]
               {:id i :load load :requests 8
                :failures (count (filter #(< % p) (repeatedly 8 #(.nextDouble rng))))}))
           (range 300)))))

(defn particle-summary [qs]
  (let [n (count qs)
        a (/ (reduce + (map first qs)) n) b (/ (reduce + (map second qs)) n)
        va (/ (reduce + (map #(let [x (- (first %) a)] (* x x)) qs)) n)
        vb (/ (reduce + (map #(let [x (- (second %) b)] (* x x)) qs)) n)
        cov (/ (reduce + (map #(* (- (first %) a) (- (second %) b)) qs)) n)]
    {:mean [a b] :sd [(Math/sqrt va) (Math/sqrt vb)]
     :correlation (/ cov (Math/sqrt (* va vb)))
     :risk-at-high-load (/ (reduce + (map #(sigmoid (+ (first %) (second %))) qs)) n)}))

(defn reference
  "Independent rectangular quadrature, using binomial sufficient statistics
  at each of the 21 load values. Constants cancel in normalized posterior."
  [rows spacing]
  (let [groups (mapv (fn [[x rs]] [x (reduce + (map :requests rs)) (reduce + (map :failures rs))])
                     (group-by :load rows))
        axes (mapv (fn [[lo hi]] (mapv #(+ lo (* spacing %))
                                       (range (inc (long (Math/round (/ (- hi lo) spacing)))))))
                   [[-6.0 1.0] [-3.0 6.0]])
        points (vec (for [a (axes 0) b (axes 1)]
                      (let [score (+ (log-prior [a b])
                                     (reduce + (map (fn [[x n k]]
                                                      (let [eta (+ a (* b x))]
                                                        (- (* k eta) (* n (softplus eta))))) groups)))]
                        [a b score])))
        top (reduce max (map #(nth % 2) points))
        weighted (mapv (fn [[a b score]] [a b (Math/exp (- score top))]) points)
        z (reduce + (map #(nth % 2) weighted))
        avg (fn [f] (/ (reduce + (map (fn [[a b w]] (* w (f a b))) weighted)) z))
        ma (avg (fn [a _] a)) mb (avg (fn [_ b] b))
        va (avg (fn [a _] (* (- a ma) (- a ma))))
        vb (avg (fn [_ b] (* (- b mb) (- b mb))))
        cov (avg (fn [a b] (* (- a ma) (- b mb))))
        boundary (/ (reduce + (map (fn [[a b w]]
                                     (if (or (= a (first (axes 0))) (= a (peek (axes 0)))
                                             (= b (first (axes 1))) (= b (peek (axes 1)))) w 0.0)) weighted)) z)]
    {:mean [ma mb] :sd [(Math/sqrt va) (Math/sqrt vb)]
     :correlation (/ cov (Math/sqrt (* va vb)))
     :risk-at-high-load (avg (fn [a b] (sigmoid (+ a b))))
     :grid-spacing spacing :boundary-mass boundary}))

(defn errors [fit ref]
  {:mean-in-sd (mapv #(/ (Math/abs (- %1 %2)) %3) (:mean fit) (:mean ref) (:sd ref))
   :relative-sd (mapv #(Math/abs (- 1.0 (/ %1 %2))) (:sd fit) (:sd ref))
   :risk-absolute (Math/abs (- (:risk-at-high-load fit) (:risk-at-high-load ref)))})

(declare coreset-audit)

(defn fit [rows opts & [ref]]
  (let [counter (volatile! 0) started (System/nanoTime)]
    (binding [*calls* counter]
      (let [state (reduce scmc/append-batch (scmc/start model opts) (partition-all batch-size rows))]
        (cond-> {:summary (particle-summary (:particles state))
                 :calls @counter :elapsed-seconds (/ (- (System/nanoTime) started) 1e9)
                 :coreset-size (count (:coreset state)) :max-coreset-size (:max-coreset-size state)
                 :max-retained-coreset-size (:max-retained-coreset-size state)
                 :max-transient-coreset-size (:max-transient-coreset-size state)
                 :moves (:moves state) :acceptance (/ (:accepted state) (double (:moves state)))
                 :last-update (:last-update state) :contract (:inference-contract (scmc/result state))}
          ref (assoc :audit (coreset-audit state rows ref)))))))

(defn coreset-audit
  "A full-history audit on nine parameter probes; not a bounded-stream
  diagnostic and not a convergence certificate. Centering removes constants."
  [state rows ref]
  (let [[a b] (:mean ref) [sa sb] (:sd ref)
        residuals (vec (for [i [-1.0 0.0 1.0] j [-1.0 0.0 1.0]]
                         (let [q [(+ a (* i sa)) (+ b (* j sb))]]
                           (- (reduce + (map (fn [[w row]] (* w (log-lik q row))) (:coreset state)))
                              (reduce + (map #(log-lik q %) rows))))))
        mean (/ (reduce + residuals) (count residuals))]
    {:centered-log-likelihood-rms
     (Math/sqrt (/ (reduce + (map #(let [e (- % mean)] (* e e)) residuals)) (count residuals)))
     :probes (count residuals) :requires-full-history? true}))

(defn valid-rows? [rows]
  (and (vector? rows) (= (count rows) (count (set (map :id rows))))
       (every? (fn [{:keys [id load requests failures]}]
                 (and (some? id) (number? load) (Double/isFinite (double load))
                      (<= -1.0 load 1.0) (pos-int? requests)
                      (nat-int? failures) (<= failures requests))) rows)))

(defn advance-safely
  "Retry a low-ESS candidate as smaller batches, from its persistent parent.
  Refuse if an individual observation remains degenerate. Adaptive scheduling
  does not certify evidence or posterior accuracy."
  [engine batch]
  (let [batch (vec batch)
        next (scmc/append-batch engine batch)
        ess (get-in next [:last-update :ess-fraction])]
    (cond
      (>= ess 0.1) {:engine next :minimum-ess ess :splits 0}
      (= 1 (count batch)) (throw (ex-info "Observation needs recovery" {:type ::low-ess :ess ess}))
      :else
      (let [middle (quot (count batch) 2)
            left (advance-safely engine (subvec batch 0 middle))
            right (advance-safely (:engine left) (subvec batch middle))]
        {:engine (:engine right) :minimum-ess (min (:minimum-ess left) (:minimum-ess right))
         :splits (+ 1 (:splits left) (:splits right))}))))

(def snapshot-every
  "Batches between persistent snapshots of the inference state."
  4)

(def max-snapshots
  "Recent snapshots kept besides the prior's state."
  8)

(defn owner-state
  "An owner's initial value: no observations, the prior's SCMC state, and
  that state as the first snapshot."
  [opts]
  (let [engine (scmc/start model opts)]
    {:revision 0 :rows [] :engine engine :receipt {:status :ready :revision 0}
     :snapshots [{:index 0 :engine engine}] :canonical? true}))

(defn advance-rows
  "Advance `engine`, which has consumed `index` rows, by `rows` in batches
  of `batch-size` (each split on low ESS by `advance-safely`). When
  `canonical?` (the engine is what a replay from the prior in batches of
  `batch-size` gives), every `snapshot-every`-th full batch boundary is
  recorded as a snapshot: a split never moves a boundary, since a batch is
  retried within its own rows."
  [engine index rows canonical?]
  (reduce (fn [{:keys [engine index minimum-ess splits snapshots]} batch]
            (let [next (advance-safely engine batch)
                  index (+ index (count batch))]
              {:engine (:engine next) :index index
               :minimum-ess (min minimum-ess (:minimum-ess next))
               :splits (+ splits (:splits next))
               :snapshots (cond-> snapshots
                            (and canonical? (= batch-size (count batch))
                                 (zero? (mod index (* snapshot-every batch-size))))
                            (conj {:index index :engine (:engine next)}))}))
          {:engine engine :index index :minimum-ess 1.0 :splits 0 :snapshots []}
          (partition-all batch-size rows)))

(defn first-change
  "The first index at which `rows` differs from `old`."
  [old rows]
  (let [n (min (count old) (count rows))]
    (or (first (filter #(not= (old %) (rows %)) (range n))) n)))

(defn retained-snapshots
  "The prior's snapshot and the `max-snapshots` most recent others."
  [snapshots]
  (into [(first snapshots)] (take-last max-snapshots (rest snapshots))))

(defn update-owner!
  "Single synchronous tracked consumer only. All inference precedes reset!;
  no RNG or inference in a CAS callback. Ownership is world-local.
  An append advances the current state. A historical change replays the
  corrected log from the last snapshot before its first changed row: the
  result is `=` to a replay from the prior, at a cost that grows with the
  replayed suffix."
  [owner snapshot]
  (let [previous @owner
        {:keys [revision base-revision rows scorer]} snapshot
        reason (cond
                 (not= scorer scorer-id) :scorer-changed
                 (not (valid-rows? rows)) :invalid-observations
                 (= revision (:revision previous)) (when (not= rows (:rows previous)) :revision-conflict)
                 (not= base-revision (:revision previous)) :stale-base
                 (not (and (integer? revision) (> revision (:revision previous)))) :stale-revision)]
    (cond
      reason {:status :rejected :reason reason :revision (:revision previous)}
      (= revision (:revision previous)) (:receipt previous)
      :else
      (try
        (let [old (:rows previous)
              append? (and (<= (count old) (count rows)) (= old (subvec rows 0 (count old))))
              operation (if append? :append :replay)
              snapshots (or (:snapshots previous) [{:index 0 :engine (scmc/initial (:engine previous))}])
              from (if append?
                     {:index (count old) :engine (:engine previous)}
                     (let [change (first-change old rows)]
                       (last (filter #(<= (:index %) change) snapshots))))
              ;; replay starts on the canonical batch grid; an append keeps
              ;; it while the log so far ended on a batch boundary
              canonical? (if append?
                           (and (:canonical? previous true) (zero? (mod (count old) batch-size)))
                           true)
              counter (volatile! 0)
              started (System/nanoTime)
              advanced (binding [*calls* counter]
                         (advance-rows (:engine from) (:index from) (subvec rows (:index from)) canonical?))
              state (:engine advanced)
              receipt (cond-> {:status :updated :operation operation :revision revision
                               :observations (count rows) :calls @counter
                               :elapsed-seconds (/ (- (System/nanoTime) started) 1e9)
                               :summary (particle-summary (:particles state))
                               :minimum-ess-fraction (:minimum-ess advanced)
                               :batch-splits (:splits advanced)
                               :weight-health :adequate
                               :posterior-accuracy :not-assessed
                               :coreset-size (count (:coreset state)) :last-update (:last-update state)
                               :inference-contract (:inference-contract (scmc/result state))}
                        (not append?) (assoc :replayed-from (:index from)
                                             :replayed-observations (- (count rows) (:index from))))]
          (reset! owner {:revision revision :rows rows :engine state :receipt receipt
                         :canonical? canonical?
                         :snapshots (retained-snapshots
                                     (into (filterv #(<= (:index %) (:index from)) snapshots)
                                           (:snapshots advanced)))})
          receipt)
        (catch clojure.lang.ExceptionInfo e
          (if (= ::low-ess (:type (ex-data e)))
            {:status :needs-recovery :reason :low-ess :revision (:revision previous)
             :requested-revision revision :ess-fraction (:ess (ex-data e))}
            (throw e)))))))

(defn corrected [rows]
  ;; Repair a historical ingest bug that undercounted ten older windows.
  (reduce (fn [out i] (update-in out [i :failures] #(min 8 (+ % 3)))) rows (range 60 70)))

(def acknowledgement-timeout-ms
  "How long a publication waits for its observer's acknowledgement."
  30000)

(defn- consumer
  "The single tracked consumer of `source`: each snapshot published there
  advances `owner` (`update-owner!`). Its result acknowledges the
  publication it consumed, by number, with the owner's receipt."
  [source owner]
  (spin (let [snapshot (iv/get-new (track source))]
          {:publication (::publication snapshot)
           :receipt (update-owner! owner (dissoc snapshot ::publication))})))

(defn- observer
  "Observes the consumer `c`: {:queue q :stop f}, `q` receiving every result
  it delivers, `f` withdrawing the observation."
  [c]
  (let [q (LinkedBlockingQueue.)]
    {:queue q :stop (spindel/observe! c (fn [v err?] (.put q [v err?])))}))

(defn- acknowledged
  "The receipt of publication `n`, once the observer has delivered the
  consumer's result for it: the acknowledgement that the update ran. Earlier
  results the observer delivered are skipped."
  [{:keys [^LinkedBlockingQueue queue]} n]
  (loop []
    (let [[v err? :as item] (.poll queue acknowledgement-timeout-ms TimeUnit/MILLISECONDS)]
      (cond
        (nil? item) (throw (ex-info "Reactive telemetry timed out" {:publication n}))
        err? (throw (if (instance? Throwable v)
                      v
                      (ex-info "The telemetry consumer failed" {:publication n :error v})))
        (= n (:publication v)) (:receipt v)
        :else (recur)))))

(defn- release!
  "Release world `w` and join its shutdown."
  [w]
  (spindel/release-world! w)
  (when-not (spindel/await-complete w acknowledgement-timeout-ms false)
    (throw (ex-info "A telemetry world did not complete after release" {}))))

(defn- releasing
  "`(f)`, then `w` released and joined (`release!`). A failure of `f` is
  rethrown, with a failed release attached to it as suppressed."
  [w f]
  (let [r (try (f)
               (catch Throwable t
                 (try (release! w) (catch Throwable e (.addSuppressed t e)))
                 (throw t)))]
    (release! w)
    r))

(defn reactive-demo [opts]
  (let [world (spindel/world)
        publications (atom 0)]
    (releasing
     world
     (fn []
       (binding [spindel/*world* world]
         (let [rows (observations)
               source (spindel/signal {:revision 0 :base-revision 0 :rows [] :scorer scorer-id ::publication 0})
               owner (spindel/atom (owner-state opts))
               c (consumer source owner)
               acks (observer c)
               _ (acknowledged acks 0)
               ;; publish in the world `source` and `acks` belong to; the
               ;; observer's acknowledgement, not a drained engine, says the
               ;; update ran
               publish (fn [source acks snapshot]
                         (let [n (swap! publications inc)]
                           (spindel/write! source (assoc snapshot ::publication n))
                           (acknowledged acks n)))
               in-branch (fn [snapshot f]
                           (let [branch (spindel/fork! world)]
                             (releasing
                              branch
                              (fn []
                                (binding [spindel/*world* branch]
                                  (let [branch-acks (observer (spindel/in-world branch c))]
                                    (try
                                      (f (publish (spindel/in-world branch source) branch-acks snapshot))
                                      (finally ((:stop branch-acks))))))))))
               snapshots [{:revision 1 :base-revision 0 :rows (subvec rows 0 60)}
                          {:revision 2 :base-revision 1 :rows (subvec rows 0 180)}
                          {:revision 3 :base-revision 2 :rows rows}
                          {:revision 4 :base-revision 3 :rows (corrected rows)}]
               updates (mapv #(publish source acks (assoc % :scorer scorer-id)) snapshots)
               before (:engine @owner)
               refusals [(publish source acks {:revision 5 :base-revision 2 :rows rows :scorer scorer-id})
                         (publish source acks {:revision 5 :base-revision 4 :rows rows :scorer :other})
                         (publish source acks {:revision 5 :base-revision 4 :rows [(first rows) (first rows)] :scorer scorer-id})]
               stable? (= before (:engine @owner))
               duplicate (publish source acks (assoc (peek snapshots) :scorer scorer-id))
               current #(:receipt (spindel/value c acknowledgement-timeout-ms nil))
               branch-result (in-branch {:revision 5 :base-revision 4 :scorer scorer-id
                                         :rows (conj (corrected rows) {:id 300 :load 1.0 :requests 8 :failures 8})}
                                        identity)
               isolated? (and (= 5 (:revision branch-result)) (= 4 (:revision @owner))
                              (= before (:engine @owner)) (= duplicate (current)))
               stress-result (in-branch {:revision 5 :base-revision 4 :scorer scorer-id
                                         :rows (conj (corrected rows)
                                                     {:id 300 :load 1.0 :requests 10000 :failures 0})}
                                        ;; the branch's owner: a refused update left it as it was
                                        (fn [out] (assoc out :unchanged? (= before (:engine @owner)))))]
           ((:stop acks))
           {:updates updates :refusals refusals :unchanged-after-refusals? stable?
            :duplicate-is-noop? (= duplicate (peek updates))
            :fork-isolated? isolated? :branch-result branch-result :stress-result stress-result}))))))

(defn write-tables! [result output]
  (spit (str output ".fits.tsv")
        (str "memory\tseed\tmean_error_sd\tsd_error_fraction\tlikelihood_calls\taudit_rms\n"
             (apply str (map (fn [fit]
                               (str (str/join "\t" [(:memory fit) (:seed fit)
                                                    (apply max (get-in fit [:errors :mean-in-sd]))
                                                    (apply max (get-in fit [:errors :relative-sd]))
                                                    (:calls fit) (get-in fit [:audit :centered-log-likelihood-rms])]) "\n"))
                             (:fits result)))))
  (spit (str output ".updates.tsv")
        (str "revision\treference_risk\tscmc_risk\n"
             (apply str (map (fn [update ref]
                               (str (str/join "\t" [(:revision update) (:risk-at-high-load ref)
                                                    (get-in update [:summary :risk-at-high-load])]) "\n"))
                             (get-in result [:reactive :updates]) (:references result))))))

(defn -main [output]
  (let [rows (observations)
        data [(subvec rows 0 60) (subvec rows 0 180) rows (corrected rows)]
        references (mapv #(reference % 0.05) data)
        demo (reactive-demo {:particles 800 :memory 128 :seed 31})
        result {:model :binomial-logistic-v1 :truth [-2.0 2.0] :batch-size batch-size
                :references references
                :grid-check (mapv #(errors (reference % 0.1) %2) data references)
                :reactive (update demo :updates (fn [updates]
                                                  (mapv #(assoc %1 :errors (errors (:summary %1) %2)) updates references)))
                :fits (vec (for [memory [8 32 64 128 300] seed [31 32 33]]
                             (let [r (fit rows {:particles 800 :memory memory :seed seed} (references 2))]
                               (assoc r :memory memory :seed seed :errors (errors (:summary r) (references 2))))))
                :heap-max-mib (/ (.maxMemory (Runtime/getRuntime)) 1048576)}]
    (spit output (pr-str result))
    (write-tables! result output)
    (dissoc result :fits)))
