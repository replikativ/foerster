(ns org.replikativ.foerster.core
  "The public entry to inference: a common dispatcher for built-in batch methods (`infer`),
  the methods' own entry points, and the modelling primitives re-exported.

  World-backed inference runs a probabilistic program through savepoint handlers: SMC
  (`foerster.inference.smc`) for the particle methods — smc-infer,
  importance-sampling, pimh-infer, pgibbs-infer, pgas-infer, ipmcmc-infer
  (`foerster.inference.pmcmc`) and bbvi-infer (`foerster.inference.bbvi`),
  whose latent sites a `:proposal` may decide (`foerster.proposal`) — and
  replay plus accept over traces (`foerster.runtime.trace`) for the Markov
  kernels of kernel-infer. Compiled random-walk MH, numeric SCMC and block
  optimizers run directly.

  Pure inference (`:world-policy :fresh`, the default) runs in fresh worlds;
  `:world-policy :fork` in canonical forks of the caller's world
  (`foerster.inference.worlds`; methods that run several times fork the
  caller once, `foerster.runtime.canonical`). Particle measures hold
  `Sample`s with the program result and settled trace.
  Errors keep this namespace's keywords wherever they are raised.

  The `-op` functions return CPS operations resolving an EmpiricalMeasure,
  the others tasks of one;
  post-processing is measure-centric (query, predict:
  `foerster.inference.posterior`)."
  (:refer-clojure :exclude [await])
  (:require [org.replikativ.foerster.runtime.async :as async :refer [await-op]]
            [org.replikativ.foerster.measure :as m]
            [org.replikativ.foerster.weights :as weights]
            [org.replikativ.foerster.moves.kernel :as k]
            [org.replikativ.foerster.moves.transition :as transition]
            [org.replikativ.foerster.inference.smc2 :as smc2]
            [org.replikativ.foerster.inference.worlds
             :refer [check-options! refuse-authority! particle-options smc-options
                     on-savepoints particles enumeration]]
            [org.replikativ.foerster.inference.pmcmc :as pmcmc]
            [org.replikativ.foerster.inference.bbvi :as bbvi]
            [org.replikativ.foerster.inference.posterior :as posterior]
            [org.replikativ.foerster.inference.parallel-tempering :as parallel-tempering]
            [org.replikativ.foerster.inference.tempering :as tempering]
            [org.replikativ.foerster.runtime.canonical :as canonical :refer [frozen-source with-frozen-caller]]
            [org.replikativ.foerster.runtime.lifetime :as lt]
            #?(:clj [org.replikativ.foerster.analysis :as analysis])
            #?(:clj [org.replikativ.foerster.inference.compiled :as compiled])
            #?(:clj [org.replikativ.foerster.inference.planning :as planning])
            #?(:clj [org.replikativ.foerster.inference.compiled-tempering :as numeric])
            [org.replikativ.spindel.core :as spindel :refer [task]]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.effects :as effects]))

;; =============================================================================
;; Modelling primitives
;; =============================================================================

;; Re-exported from foerster.effects so that a model needs one require besides
;; the distributions:
;;   (require '[org.replikativ.foerster.core :as infer
;;              :refer [sample observe factor]])
;; Effects are recognized by their qualified symbol, so the re-exported names
;; are registered with the same handlers (as spindel.core does for await).

(def sample "See `org.replikativ.foerster.effects/sample`." effects/sample)
(def observe "See `org.replikativ.foerster.effects/observe`." effects/observe)
(def factor "See `org.replikativ.foerster.effects/factor`." effects/factor)
(def deterministic "See `org.replikativ.foerster.effects/deterministic`." effects/deterministic)
(def intervene! "See `org.replikativ.foerster.effects/intervene!`." effects/intervene!)

(effects/register-probabilistic-effects! "org.replikativ.foerster.core")

;; Tracked regions (`tracked-model`, `tracked`, `keyed`) are macros of
;; `org.replikativ.foerster.tracked`, their one home in both runtimes.

;; =============================================================================
;; Markov chains
;; =============================================================================

(defn kernel-infer-op
  "Run `num-chains` independent Markov chains of `kernel` (a Markov kernel,
  `foerster.moves.kernel`: `single-site-mh-kernel`, `random-walk-mh-kernel`,
  `block-gibbs-kernel`, `hmc-kernel`, `nuts-kernel`, their `cycle` and
  `mixture`, …) on `model-task`. A site proposal is not a kernel: it goes to
  the particle methods as `:proposal` (`foerster.proposal`).

  Options:
    :seed          the run's seed: the same seed, the same draws, whatever
                   the executor; without it the process generator
                   (`random/set-seed!`) seeds the run
    :executor      the executor for fresh JVM root worlds
    :world-policy  :fresh (default), or :fork: each chain runs in a fork of
                   frozen snapshot of the caller's Spindel-managed state.
                   Forks inherit the source executor and refuse world overrides.
                   Chains reuse work incrementally only for runs that
                   wrote no world state (`foerster.runtime.trace/reexecute`)

  Returns: a CPS operation resolving the EmpiricalMeasure, the chains' draws (`:samples :all`) or
  last states (`:samples :final`), as the kernel's output options say."
  [model-task kernel num-chains & [opts]]
  (when-not (k/markov-kernel? kernel)
    (throw (ex-info (str "kernel-infer runs Markov kernels; a site proposal goes to smc-infer or "
                         "importance-sampling as :proposal")
                    {:type ::not-a-markov-kernel :kernel kernel})))
  (refuse-authority! opts "A Markov chain")
  (check-options! opts #{:executor :world-policy :world-opts :seed})
  ;; Markov-chain kernels are replay plus accept over traces; each chain is
  ;; independent. Under :fork every chain forks the inference's one frozen
  ;; fork of the caller's world.
  (with-frozen-caller opts #(transition/infer model-task kernel num-chains %)))

;; =============================================================================
;; Particle methods (worlds and options: `foerster.inference.worlds`)
;; =============================================================================

(defn smc-infer-op
  "Sequential Monte Carlo: `num-particles` particles run `model-task` (a
  function creating a task); at observation and explicit factor barriers
  the population is resampled when its effective sample size falls below
  `:resample-threshold`·N. Runs on savepoints (`foerster.inference.smc/smc`); the measure holds `Sample`s, and its
  `m/log-marginal` estimates the evidence.

  Options:
    :resample-threshold  ESS fraction below which to resample (default 0.5)
    :world-policy        :fresh (default): fresh worlds; :fork: canonical
                         forks of the caller's Spindel-managed state
                         (doc/worlds.md). Forks refuse world overrides.
    :executor            the executor for fresh JVM roots (default: Spindel's)
    :proposal            a `foerster.proposal` the latent sites are drawn
                         from (default the prior); the weights correct for it
    :policy              a `foerster.runtime.trace/policy` deciding the sites
                         (constraints, interventions)
    :anchors, :rejuvenate  resample-move: after each resampling, MH moves
                         from anchored sites (`foerster.inference.smc/smc`; :fresh only)

  Returns a CPS operation resolving the EmpiricalMeasure.

    (spindel/with-world world (spindel/value (smc-infer model 1000)))   ; at the REPL
    (task (query (await-op (smc-infer-op model 1000)) identity))"
  [model-task num-particles & [opts]]
  (check-options! opts (conj (into particle-options smc-options) :batch))
  (particles model-task num-particles opts))

#?(:clj
   (defn- applied-model [model]
     (or (analysis/application-parts model)
         (analysis/applied model)
         (throw (ex-info ":compiled? needs a model made by foerster.analysis/model"
                         {:type ::not-an-analysis-model})))))

(defn tempered-infer-op
  "Tempered SMC (`foerster.inference.tempering`): `num-particles` complete runs of
  `model-task`, moved from the prior to the posterior through the targets
  p(x)·L(x)^β with an adaptive schedule of β. Explores posteriors whose
  modes a Markov chain cannot cross, and estimates the evidence (its
  contract says `:unverified`: the schedule adapts to the population).

  Options: `:ess-target` (0.5), `:moves` (single-site MH moves per particle
  per step; default a sweep), `:kernel` (a Markov kernel that moves the
  particles instead, `foerster.inference.tempering/tempered`), `:scale` (2.38), `:waste-free` P, `:max-steps`,
  `:executor` (fresh JVM roots), `:seed`, and `:world-policy` (:fork: every
  particle in a fork of one frozen fork of the caller's world, without
  incremental reuse).

  On the JVM, :compiled? true requests numeric particles for static models
  with real-line latents. Choose :proposal :independent (default) or
  :random-walk. Use the trace backend for :kernel or :world-policy :fork.

  Returns a CPS operation resolving the EmpiricalMeasure; `:temperatures` holds the
  schedule."
  [model-task num-particles & [opts]]
  (refuse-authority! opts "Tempered SMC")
  (let [common #{:ess-target :moves :scale :waste-free :max-steps :executor :seed :world-policy}
        options (dissoc opts :compiled?)]
    (if (:compiled? opts)
      #?(:clj
         (do
           (check-options! options (conj common :proposal))
           (when-not (= :fresh (:world-policy options :fresh))
             (throw (ex-info "Compiled tempering runs without worlds" {:type ::invalid-world-policy})))
           (let [[model args] (applied-model model-task)]
             (with-frozen-caller options
               #(on-savepoints (numeric/tempered (apply compiled/compile-pointwise model args)
                                                 num-particles (dissoc % :world-policy))))))
         :cljs (throw (ex-info ":compiled? runs on the JVM" {:type ::compiled-on-cljs})))
      (do
        (check-options! options (conj common :kernel :world-opts))
        (with-frozen-caller options
          #(on-savepoints (tempering/tempered model-task num-particles (canonical/run-options %))))))))

(defn parallel-tempering-infer-op
  "Non-reversible parallel tempering (`foerster.inference.parallel-tempering`) of a
  `model-task` that is one block site with a `:sample` and
  `:sample-log-density`: `num-chains` chains on the path from that draw
  density to the posterior, swapping states between neighbours, with the
  schedule tuned over `:rounds` rounds of doubling length (default 10).

  Options: `:rounds`, `:steps` (random-walk steps per chain per scan),
  `:executor` (fresh JVM roots), `:seed`, and `:world-policy` (:fork: the
  program runs in a fork of the caller's world).

  Returns a CPS operation resolving the EmpiricalMeasure of the last round's
  target-chain states; `m/log-marginal` is the stepping-stone evidence and
  `:temperatures`, `:barrier`, `:local-barrier`, `:round-trips` and
  `:swap-acceptance` diagnose the run."
  [model-task num-chains & [opts]]
  (refuse-authority! opts "Parallel tempering")
  (check-options! opts #{:rounds :steps :executor :seed :world-policy :world-opts})
  (with-frozen-caller opts
    #(on-savepoints (parallel-tempering/parallel-tempering
                     model-task (assoc (canonical/run-options %) :chains num-chains)))))

(defn importance-sampling-op
  "Importance sampling: `num-samples` runs of `model-task`, each weighted by
  its observations, never resampled (savepoint SMC with
  `:resample-threshold` 0). Options and result as for `smc-infer`."
  [model-task num-samples & [opts]]
  (check-options! opts (disj particle-options :resample-threshold))
  ;; savepoint SMC that never resamples: ESS never falls below 0
  (particles model-task num-samples (assoc opts :resample-threshold 0.0)))

(def ^{:arglists '([model-task num-particles num-iterations & [opts]])} pimh-infer-op
  "Particle independent Metropolis-Hastings. See `org.replikativ.foerster.inference.pmcmc/pimh-infer`."
  pmcmc/pimh-infer)

(def ^{:arglists '([model-task num-particles num-iterations & [opts]])} pgibbs-infer-op
  "Particle Gibbs (conditional SMC). See `org.replikativ.foerster.inference.pmcmc/pgibbs-infer`."
  pmcmc/pgibbs-infer)

(def ^{:arglists '([model-task num-particles num-iterations & [opts]])} pgas-infer-op
  "Particle Gibbs with ancestor sampling. See `org.replikativ.foerster.inference.pmcmc/pgas-infer`."
  pmcmc/pgas-infer)

(def ^{:arglists '([model-task num-particles num-iterations & [opts]])} ipmcmc-infer-op
  "Interacting particle MCMC. See `org.replikativ.foerster.inference.pmcmc/ipmcmc-infer`."
  pmcmc/ipmcmc-infer)

(def ^{:arglists '([model-task num-particles num-iterations & [opts]])} bbvi-infer-op
  "Black-box variational inference. See `org.replikativ.foerster.inference.bbvi/bbvi-infer`."
  bbvi/bbvi-infer)

(def ^{:arglists '([measure])} get-variational-dists
  "The learned {address distribution} of a `bbvi-infer` result. See `org.replikativ.foerster.inference.bbvi/get-variational-dists`."
  bbvi/get-variational-dists)

;; =============================================================================
;; Reading a posterior (`foerster.inference.posterior`)
;; =============================================================================

(def ^{:arglists '([measure query-fn])} query
  "Weighted statistics of a function of the program's value. See `org.replikativ.foerster.inference.posterior/query`."
  posterior/query)

(def ^{:arglists '([measure pred-fn num-samples])} predict
  "Draws from a measure, each passed to `pred-fn`. See `org.replikativ.foerster.inference.posterior/predict`."
  posterior/predict)

(def ^{:arglists '([model measure n & [{:keys [interventions]}]])} predictive
  "Posterior predictive draws of `model`. See `org.replikativ.foerster.inference.posterior/predictive`."
  posterior/predictive)

;; =============================================================================
;; One call shape
;; =============================================================================

(def ^:private infer-methods
  #{:enumerate :importance :smc :tempered :parallel-tempering :pimh :pgibbs :pgas :ipmcmc :bbvi :mh :rmh :nuts :kernel :pmmh})

(def ^:private sizes-of-every-method
  {:particles true :iterations true :chains true :burn true :step-size true :kernel true})

(def ^:private method-sizes
  "The size options each method of `infer` takes; a kernel's `:burn` and
  output belong to the kernel itself."
  (let [particles #{:particles}
        sweeps #{:particles :iterations}
        chains #{:iterations :chains :burn}]
    {:enumerate #{} :importance particles :smc particles :tempered (conj particles :kernel)
     :parallel-tempering #{:chains}
     :pimh sweeps :pgibbs sweeps :pgas sweeps :ipmcmc sweeps :bbvi sweeps
     :mh chains :rmh (conj chains :step-size) :nuts (conj chains :step-size)
     :kernel #{:kernel :chains}
     :pmmh #{:particles :iterations :burn}}))

(defn- pmmh
  "PMMH (`smc2/pmmh`) in the worlds `opts`' `:world-policy` names: under
  `:fork` the initial θ is drawn, and every iteration's SMC runs, in
  canonical worlds forked from one frozen fork of the caller's world.
  No `:authority` yet."
  [model n-particles iterations opts]
  (refuse-authority! opts "PMMH")
  (check-options! opts (into (into particle-options smc-options)
                             #{:params :propose :scale :burn :filter :allow-unverified-evidence?}))
  (with-frozen-caller opts
    (fn [o]
      (on-savepoints
       (smc2/pmmh model n-particles iterations
                  (if-let [source (frozen-source o)]
                    (assoc (dissoc o :world-policy ::source :world-opts)
                           :canonical-source source :world-opts (:world-opts o)
                           :filter (fn [model n smc-opts]
                                     (particles model n (assoc smc-opts :world-policy :fork ::source source
                                                               :world-opts (:world-opts o)))))
                    (dissoc o :world-policy)))))))

(defn- compiled-rmh
  "`:rmh` on the model compiled (`foerster.inference.compiled`): the thunk must apply
  an `analysis/model` whose structure is static given its arguments.
  JVM-only; continuous latents, single-site random-walk MH with
  a fixed step; the chains run on `:executor` (see `foerster.inference.compiled`)."
  #?(:clj [model iterations burn step-size chains opts plan]
     :cljs [_model _iterations _burn _step-size _chains _opts _plan])
  #?(:clj
     (let [_ (when-let [misplaced (seq (filter #{:world-policy :world-opts :authority :grant} (keys opts)))]
               ;; Compiled code has no worlds: it cannot fork the caller's
               ;; world, and an option it would ignore is refused. A model
               ;; that needs application state reads it once and passes it
               ;; in as data.
               (when (or (not= #{:world-policy} (set misplaced)) (not= :fresh (:world-policy opts)))
                 (throw (ex-info (str ":compiled? runs without worlds; read application state once and "
                                      "pass it to the model as data. Refused: " (vec misplaced))
                                 {:type ::invalid-world-policy :options (vec misplaced)
                                  :world-policy (:world-policy opts) :supported #{:fresh}}))))
           [m args] (applied-model model)]
       (with-frozen-caller (dissoc opts :world-policy)
         (fn [o]
           (on-savepoints (compiled/rmh (if-let [graph (planning/graph plan)]
                                          (compiled/compile-graph m args (case (:pointwise? opts)
                                                                           true :pointwise
                                                                           false :model
                                                                           :deferred) graph)
                                          (apply (if (:pointwise? opts) compiled/compile-pointwise compiled/compile-model) m args))
                                        (cond-> (lt/carry {:iterations iterations :burn (or burn 0) :chains (or chains 4)
                                                           :seed (:seed opts) :executor (:executor opts)}
                                                          o)
                                          step-size (assoc :step-size step-size)))))))
     :cljs (throw (ex-info ":compiled? runs on the JVM" {:type ::compiled-on-cljs}))))

#?(:clj
   (defn explain-inference
     "Explain JVM RMH selection without running the model or emitting code.
     A forced backend is a request and is validated at execution."
     [model opts]
     (when-not (= :rmh (:method opts))
       (throw (ex-info "Only RMH has automatic backend selection" {:method (:method opts)})))
     (planning/explain model opts)))

(defn infer-op
  "Run `model` under the inference method `(:method opts)` — one call shape
  for every method, as Anglican's `doquery`:

    (infer/infer model {:method :smc :particles 1000})
    (infer/infer model {:method :mh :iterations 4000 :chains 4 :burn 1000})
    (infer/infer model {:method :pmmh :particles 100 :iterations 2000
                          :params #{:drift}})

  Methods and their sizes:
    :enumerate                          (exact; finite supports only,
                                        :max-branches; :policy, :seed,
                                        :world-policy as for :smc)
    :importance :smc :tempered          :particles
    :parallel-tempering                 :chains (temperatures, default 10),
                                        :rounds; one block site
    :pimh :pgibbs :pgas :ipmcmc :bbvi   :particles :iterations
    :mh :rmh :nuts                      :iterations per chain, :chains (default
                                        4), :burn, :step-size (:rmh, :nuts);
                                        every draw after :burn is kept; :nuts
                                        adapts during :burn (block sites),
                                        from :step-size and :inverse-metric,
                                        each chain jittered around :init
                                        unless :jitter false
                                        (`k/nuts-kernel`). :rmh with
                                        :execution :auto (JVM default) selects
                                        numeric execution for eligible applications.
                                        :trace requires worlds. :compiled or
                                        :compiled? true (JVM) runs on the
                                        model compiled to plain functions
                                        (`foerster.inference.compiled`): a model from
                                        `analysis/model` whose structure is
                                        static, else refused with the
                                        reasons. Traces hold latent values.
                                        :pointwise? true also retains
                                        observation scores for LOO and WAIC
    :kernel                             :kernel (a `foerster.moves.kernel` Markov
                                        kernel) and :chains
    :pmmh                               :particles per SMC, :iterations,
                                        :params (and `smc2/pmmh` options)
  The other options go to the method (see its function). Returns a CPS
  operation resolving the measure."
  [model {:keys [method particles iterations chains burn step-size kernel] :as opts}]
  (when-not (infer-methods method)
    (throw (ex-info (str "Unknown inference method " method)
                    {:type ::unknown-method :method method :methods infer-methods})))
  (let [allowed (method-sizes method)
        misplaced (remove allowed (filter #(contains? opts %) (keys sizes-of-every-method)))]
    (when (seq misplaced)
      (throw (ex-info (str "Options " (vec misplaced) " do not apply to " method)
                      {:type ::unknown-options :method method :options (vec misplaced)
                       :supported allowed}))))
  (let [rest-opts (dissoc opts :method :particles :iterations :chains :burn :step-size :kernel)
        chain-output {:samples :all :burn (or burn 0)}]
    (case method
      :enumerate (enumeration model rest-opts)
      :importance (importance-sampling-op model particles rest-opts)
      :smc (smc-infer-op model particles rest-opts)
      :tempered (tempered-infer-op model particles (cond-> rest-opts kernel (assoc :kernel kernel)))
      :parallel-tempering (parallel-tempering-infer-op model (or chains 10) rest-opts)
      :pimh (pimh-infer-op model particles iterations rest-opts)
      :pgibbs (pgibbs-infer-op model particles iterations rest-opts)
      :pgas (pgas-infer-op model particles iterations rest-opts)
      :ipmcmc (ipmcmc-infer-op model particles iterations rest-opts)
      :bbvi (bbvi-infer-op model particles iterations rest-opts)
      :mh (kernel-infer-op model (k/single-site-mh-kernel iterations chain-output) (or chains 4) rest-opts)
      :rmh (let [_ (k/validate-rmh-chain! iterations (or chains 4) (or burn 0) (or step-size 0.1))
                 plan #?(:clj (planning/plan model rest-opts)
                         :cljs {:backend (if (:compiled? rest-opts) :compiled :trace)})
                 opts (dissoc rest-opts :compiled? #?@(:clj [:execution]))]
             (if (= :compiled (:backend plan))
               (do
                 (check-options! opts #{:pointwise? :executor :seed :world-policy :world-opts :authority :grant})
                 (compiled-rmh model iterations burn step-size chains opts plan))
               (kernel-infer-op model (k/random-walk-mh-kernel iterations (merge chain-output (when step-size {:step-size step-size})))
                                (or chains 4) (dissoc opts :pointwise?))))
      :nuts (let [nuts-opts [:target-accept :max-depth :metric :inverse-metric :jitter]]
              (kernel-infer-op model (k/within-gibbs
                                      (k/nuts-kernel iterations (cond-> (merge chain-output (select-keys rest-opts nuts-opts))
                                                                  step-size (assoc :step-size step-size))))
                               (or chains 4) (apply dissoc rest-opts nuts-opts)))
      :kernel (kernel-infer-op model kernel (or chains 4) rest-opts)
      :pmmh (pmmh model particles iterations (cond-> rest-opts burn (assoc :burn burn))))))

;; =============================================================================
;; Nested inference
;; =============================================================================

(defn conditional
  "Nested inference: a task resolving the posterior of `model`'s value under
  `opts` (as for `infer`) as a distribution — a categorical over the values
  the inner inference found, weighted (Anglican's `conditional`). The outer
  program samples from it, or observes against it:

    (let [guess (spindel/await (infer/conditional #(inner-model x) {:method :enumerate}))]
      (sample guess :id :their-guess))

  The inner inference uses fresh worlds by default. It can use
  `:world-policy :fork` for methods that support it in `infer`. Under exact
  enumeration the distribution is exact; otherwise it uses the inner measure,
  so it has as many atoms as distinct values. Memoize it (`process/mem`) when
  the outer program asks the same question repeatedly. A finite inner
  approximation may bias nonlinear outer computations; more outer draws do
  not remove fixed inner error, and memoization does not make it exact. The
  returned distribution carries :inference/nesting provenance metadata."
  [model opts]
  (task
   (let [measure (await-op (infer-op model opts))
         ps (m/get-particles measure)
         ws (weights/normalize (mapv second ps))
         by-value (reduce (fn [acc [[particle _] w]]
                            (update acc (m/get-value particle) (fnil + 0.0) w))
                          {} (map vector ps ws))]
     (with-meta (dist/categorical (vec (filter (comp pos? second) by-value)))
       {:inference/nesting {:kind :empirical-conditional :method (:method opts)
                            :exact? (= :enumerate (:method opts)) :particles (count ps)
                            :contract (:inference-contract measure)}}))))

;; =============================================================================
;; Entry points: tasks
;; =============================================================================
;; The `-op` functions are the drivers, CPS operations that run as host code;
;; these return spindel tasks in the current world (a body's, or the one selected with
;; `spindel/with-world`): `spindel/value` one at the REPL, `await` one in a task.

(defn smc-infer "`smc-infer-op` as a task." [& args] (async/as-task (apply smc-infer-op args)))
(defn tempered-infer "`tempered-infer-op` as a task." [& args] (async/as-task (apply tempered-infer-op args)))
(defn kernel-infer "`kernel-infer-op` as a task." [& args] (async/as-task (apply kernel-infer-op args)))
(defn parallel-tempering-infer "`parallel-tempering-infer-op` as a task." [& args]
  (async/as-task (apply parallel-tempering-infer-op args)))
(defn importance-sampling "`importance-sampling-op` as a task." [& args] (async/as-task (apply importance-sampling-op args)))
(defn infer
  "`infer-op` as a task: run `model` (a function creating a task) under the
  inference method `(:method opts)`; see `infer-op`."
  [model opts]
  (async/as-task (infer-op model opts)))
(defn pimh-infer "`pimh-infer-op` as a task." [& args] (async/as-task (apply pimh-infer-op args)))
(defn pgibbs-infer "`pgibbs-infer-op` as a task." [& args] (async/as-task (apply pgibbs-infer-op args)))
(defn pgas-infer "`pgas-infer-op` as a task." [& args] (async/as-task (apply pgas-infer-op args)))
(defn ipmcmc-infer "`ipmcmc-infer-op` as a task." [& args] (async/as-task (apply ipmcmc-infer-op args)))
(defn bbvi-infer "`bbvi-infer-op` as a task." [& args] (async/as-task (apply bbvi-infer-op args)))
