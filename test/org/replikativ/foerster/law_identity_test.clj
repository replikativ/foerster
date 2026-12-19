(ns org.replikativ.foerster.law-identity-test
  "Laws with no density (`dist/LawIdentity`, `dist/generative`): a value is
  kept only for the law it was drawn from. Their logpdf is 0 everywhere, so
  the density ratio that corrects a kept value of an ordinary law cannot
  tell a changed law apart; a kept value whose law changed upstream would
  reach traces the model cannot produce."
  (:require [clojure.test :refer [deftest is testing]]
            [org.replikativ.foerster.benchmark-test :as b]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.effects :as effects :refer [sample observe factor]]
            [org.replikativ.foerster.moves.involutive :as inv]
            [org.replikativ.foerster.random :as random]
            [org.replikativ.foerster.runtime.async :as async]
            [org.replikativ.foerster.runtime.trace :as itrace]
            [org.replikativ.foerster.tracked :as tracked :refer [tracked-model]]
            [org.replikativ.spindel.core :as spindel :refer [task]]
            [org.replikativ.spindel.savepoint :as sp]))

(defn- await-cps [operation]
  (let [result (promise)]
    ((async/op-of operation) #(deliver result [:ok %]) #(deliver result [:error %]))
    (let [outcome (deref result 60000 ::timeout)]
      (when (= ::timeout outcome) (throw (ex-info "CPS operation timed out" {})))
      (if (= :ok (first outcome)) (second outcome) (throw (second outcome))))))

(defmacro ^:private with-session [[session] & body]
  `(let [root# (spindel/world)
         ~session (sp/open! root# {:seed (random/fresh-seed)})]
     (try ~@body
          (finally (await-cps (sp/close-op ~session))
                   (spindel/release-world! root#)))))

(defn- run [session model policy]
  (await-cps (itrace/run session model policy {:anchor? itrace/anchor?})))

(defn- move [t a policy]
  (await-cps (itrace/reexecute t #{a} policy {:seed [::move a]})))

(defn- set-move [a v]
  (itrace/policy {:keep? true :draw (itrace/targeted #{a} (fn [_ _] {:value v :symmetric? true}))}))

(defn- caused-by? [type e]
  (boolean (some #(= type (:type (ex-data %))) (take-while some? (iterate ex-cause e)))))

;; Two turns: the second's law depends on the first's answer, and after :a
;; it can only answer :x. A factor prefers :y four to one.
;;   [:a :x] 0.5   [:b :x] 0.25   [:b :y] 0.25·4   (sum 1.75)
(defn- turn-1 [] (dist/generative [:turn-1] #(if (dist/draw (dist/flip 0.5)) :a :b)))
(defn- turn-2 [t1] (dist/generative [:turn-2 t1] #(if (= :a t1) :x (if (dist/draw (dist/flip 0.5)) :x :y))))

(defn- two-turns []
  (task
   (let [t1 (sample (turn-1) :id :t1)
         t2 (sample (turn-2 t1) :id :t2)]
     (factor (if (= :y t2) (Math/log 4.0) 0.0))
     [t1 t2])))

(defn- switching-turns
  "`two-turns`, but after :b the second turn is an ordinary law: a value
  drawn without a density is never kept for a law with one, nor the reverse."
  []
  (task
   (let [t1 (sample (turn-1) :id :t1)
         t2 (sample (if (= :a t1)
                      (dist/generative [:turn-2 :a] (constantly :x))
                      (dist/categorical {:x 0.5 :y 0.5}))
                    :id :t2)]
     (factor (if (= :y t2) (Math/log 4.0) 0.0))
     [t1 t2])))

(def ^:private exact {[:a :x] (/ 0.5 1.75) [:b :x] (/ 0.25 1.75) [:b :y] (/ 1.0 1.75)})

(def ^:private method-runs
  "One run of each method on `two-turns`. A single long MH chain: a move it
  wrongly rejects leaves the chain where it started, which a few short
  chains from different starts can hide. NUTS moves every latent outside a
  block by single-site MH; BBVI gives a site with no gradient no variational
  family and draws it from its law."
  [[:mh 1 #(infer/infer two-turns {:method :mh :iterations 3000 :chains 1 :burn 200})]
   [:nuts 2 #(infer/infer two-turns {:method :nuts :iterations 3000 :chains 1 :burn 200})]
   [:bbvi 3 #(infer/infer two-turns {:method :bbvi :particles 1000 :iterations 5})]
   [:smc 4 #(infer/infer two-turns {:method :smc :particles 2000})]
   [:pimh 5 #(infer/infer two-turns {:method :pimh :particles 20 :iterations 200})]
   [:pgibbs 6 #(infer/infer two-turns {:method :pgibbs :particles 20 :iterations 200})]
   [:mh-switching 7 #(infer/infer switching-turns {:method :mh :iterations 3000 :chains 1 :burn 200})]])

(deftest a-value-is-kept-only-for-its-own-law
  (doseq [[method seed run] method-runs]
    (testing method
      (let [p (b/w-distribution identity (b/weighted-values (b/run-infer seed run)))]
        (is (zero? (get p [:a :y] 0.0)) "no trace the model cannot produce")
        (doseq [[outcome q] exact]
          (is (< (Math/abs (- q (get p outcome 0.0))) 0.07) (str outcome " " (get p outcome))))))))

(deftest a-kept-value-is-not-drawn-again
  (random/set-seed! 7)
  (let [calls (atom 0)
        model (fn []
                (task
                 (let [x (sample (dist/normal 0.0 1.0) :id :x)
                       t (sample (dist/generative [:answer] #(swap! calls inc)) :id :t)]
                   (observe (dist/normal x 1.0) 0.5)
                   [x t])))]
    (with-session [s]
      (let [t (run s model (itrace/policy))
            t' (move t :x (set-move :x 0.25))]
        (is (= 1 @calls))
        (is (= 0.25 (get-in t' [:trace/entries :x :value])))
        (is (= (get-in t [:trace/entries :t :value]) (get-in t' [:trace/entries :t :value])))
        (is (:kept? (get-in t' [:trace/entries :t :note])))))))

(deftest a-value-whose-law-changed-is-drawn-again
  (random/set-seed! 8)
  (with-session [s]
    (let [t (run s two-turns (itrace/policy))
          t1 (get-in t [:trace/entries :t1 :value])
          other ({:a :b :b :a} t1)
          t' (move t :t1 (set-move :t1 other))]
      (is (= other (get-in t' [:trace/entries :t1 :value])))
      (is (:redrawn? (get-in t' [:trace/entries :t2 :note])))
      (is (not= [:a :y] (:trace/result t'))))))

;; In a tracked region, a moved item re-runs: its turn is drawn again when
;; its law changed and kept when only another site of the item moved.
(defn- tracked-turns [calls]
  (fn []
    (tracked-model []
                   #_{:clj-kondo/ignore [:unresolved-symbol]}
                   (tracked/keyed [i (range 3) :key identity]
                                  (let [z (sample (dist/flip 0.5) :id [:z i])
                                        t (sample (dist/generative [:turn i z] #(do (swap! calls inc) z)) :id [:t i])]
                                    (sample (dist/normal 0.0 1.0) :id [:u i])
                                    t)))))

(deftest a-tracked-item-draws-again-only-when-its-law-changed
  (random/set-seed! 9)
  (let [calls (atom 0)
        model (tracked-turns calls)]
    (with-session [s]
      (let [t (run s model (itrace/policy))
            before @calls
            z1 (get-in t [:trace/entries [:z 1] :value])
            flipped (move t [:z 1] (set-move [:z 1] (not z1)))
            values (fn [tr] (mapv #(get-in tr [:trace/entries [:t %] :value]) (range 3)))]
        (is (= 3 before))
        (testing "a moved item whose turn's law changed"
          (is (contains? flipped ::itrace/changed) "the cheap move re-ran the item")
          (is (= (not z1) (get-in flipped [:trace/entries [:t 1] :value])))
          (is (= (assoc (values t) 1 (not z1)) (values flipped)))
          (is (= (inc before) @calls)))
        (testing "a moved item whose turn's law is unchanged"
          (let [n @calls
                moved (move flipped [:u 1] (set-move [:u 1] 0.5))]
            (is (contains? moved ::itrace/changed))
            (is (= (values flipped) (values moved)))
            (is (= n @calls))))
        (testing "exact Gibbs refuses a candidate that draws another site again"
          (is (thrown-with-msg? Exception #"Gibbs"
                                (await-cps (itrace/update-gibbs t [:z 1] {:iteration 1})))))))))

(deftest what-needs-a-density-is-refused
  (let [law (dist/generative [:answer] (constantly :x))]
    (testing "observing"
      (with-session [s]
        (is (caused-by? ::effects/density-free-observation
                        (:trace/error (run s #(task (observe law :x)) (itrace/policy)))))))
    (testing "a proposal"
      (with-session [s]
        (is (caused-by? ::effects/density-free-proposal
                        (:trace/error (run s #(task (sample law :proposal law)) (itrace/policy)))))))
    (testing "an involutive move that changes such a site"
      (with-session [s]
        (let [t (run s two-turns (itrace/policy))
              swap {:propose (fn [_] {:aux nil :log-q 0.0})
                    :log-q (fn [_ _] 0.0)
                    :involution (fn [x _] {:choices {:t1 ({:a :b :b :a} (:t1 x))} :aux nil :log-jacobian 0.0})}]
          (is (caused-by? ::inv/density-free-site
                          (try (await-cps (inv/step t swap)) nil (catch Throwable e e)))))))
    (testing "an involutive move to a site whose law has no density after the move"
      (with-session [s]
        (let [model #(task (let [x (sample (dist/flip 0.5) :id :x)]
                             (sample (if x (dist/normal 0.0 1.0) law) :id :s)))
              t (run s model (itrace/policy {:constraints {:x true}}))
              move {:propose (fn [_] {:aux nil :log-q 0.0})
                    :log-q (fn [_ _] 0.0)
                    :involution (fn [x _] {:choices {:x (not (:x x)) :s 0.3} :aux nil :log-jacobian 0.0})}]
          (is (true? (get-in t [:trace/entries :x :value])))
          (is (caused-by? ::inv/density-free-site
                          (try (await-cps (inv/step t move)) nil (catch Throwable e e)))))))
    (testing "exact enumeration"
      (is (thrown? Exception (b/run-infer 1 #(infer/infer (fn [] (task (sample law :id :t))) {:method :enumerate})))))
    (testing "the identity"
      (is (dist/law-identity? law))
      (is (= [:answer] (dist/law-id law)))
      (is (nil? (dist/law-id (dist/normal 0.0 1.0))))
      (is (dist/same-law? (dist/normal 0.0 1.0) (dist/normal 1.0 1.0)))
      (is (dist/same-law? law (dist/generative [:answer] (constantly :y))))
      (is (not (dist/same-law? law (dist/generative [:other] (constantly :x)))))
      (is (not (dist/same-law? law (dist/normal 0.0 1.0))))
      (is (not (dist/same-law? (dist/normal 0.0 1.0) law))))))

