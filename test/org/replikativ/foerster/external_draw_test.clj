(ns org.replikativ.foerster.external-draw-test
  "Slow draws (`dist/ExternalDraw`): outside inference a site of such a law
  draws as a Spindel external operation, off its world's slice. The world
  goes on meanwhile, cancelling the site's task cancels the draw, and a
  failed draw fails the site. Under inference the inference draws, as for
  any law."
  (:require [clojure.test :refer [deftest is testing]]
            [org.replikativ.foerster.benchmark-test :as b]
            [org.replikativ.foerster.core :as infer]
            [org.replikativ.foerster.dist :as dist]
            [org.replikativ.foerster.effects :refer [sample factor]]
            [org.replikativ.spindel.core :as spindel :refer [task]])
  (:import [java.util.concurrent CountDownLatch TimeUnit]))

(defn- gate [] (CountDownLatch. 1))
(defn- wait-until [ms f]
  (let [end (+ (System/currentTimeMillis) ms)]
    (loop [] (cond (f) true (> (System/currentTimeMillis) end) false :else (do (Thread/sleep 10) (recur))))))
(defn- open! [^CountDownLatch g] (.countDown g))
(defn- wait! [^CountDownLatch g] (.await g))
(defn- wait-for [^CountDownLatch g ms] (.await g ms TimeUnit/MILLISECONDS))

(defn- slow-law
  "An external law whose draw waits for `release`; it opens `started` when
  it starts and records its thread and whether it was interrupted."
  [started release seen]
  (dist/generative [:slow] (fn []
                             (swap! seen assoc :virtual? (.isVirtual (Thread/currentThread)))
                             (open! started)
                             (try (wait! release) :answer
                                  (catch InterruptedException e
                                    (swap! seen assoc :interrupted? true)
                                    (throw e))))
                   {:external? true}))

(defmacro ^:private in-world [[w] & body]
  `(let [~w (spindel/world)]
     (try ~@body (finally (spindel/release-world! ~w)))))

(deftest a-slow-draw-does-not-hold-its-world
  (in-world [w]
            (let [started (gate) release (gate) seen (atom {})
                  slow (spindel/with-world w (task (sample (slow-law started release seen) :id :s)))]
              (is (wait-for started 10000) "the draw started")
              (testing "the world runs other work while the draw waits"
                (is (= :other (spindel/with-world w (spindel/value (task :other) 5000 ::timeout)))))
              (is (true? (:virtual? @seen)) "on a thread of its own")
              (open! release)
              (is (= :answer (spindel/value slow 5000 ::timeout))))))

(deftest cancelling-the-site-cancels-the-draw
  (in-world [w]
            (let [started (gate) release (gate) seen (atom {})
                  slow (spindel/with-world w (task (sample (slow-law started release seen) :id :s)))]
              (is (wait-for started 10000))
              (spindel/cancel-task! slow)
              (is (= ::cancelled (try (spindel/value slow 5000 ::timeout)
                                      (catch Exception e (if (spindel/cancelled? e) ::cancelled e)))))
              (is (wait-until 5000 #(:interrupted? @seen)) "the draw's thread was interrupted"))))

(deftest a-failed-draw-fails-the-site
  (in-world [w]
            (let [law (dist/generative [:failing] #(throw (ex-info "model unavailable" {::reason :down})) {:external? true})
                  t (spindel/with-world w (task (sample law :id :s)))]
              (is (= :down (try (spindel/value t 5000 ::timeout)
                                (catch Exception e (some (comp ::reason ex-data) (take-while some? (iterate ex-cause e))))))))))

(deftest a-fork-while-a-draw-waits
  (in-world [w]
            (let [started (gate) release (gate) seen (atom {})
                  slow (spindel/with-world w (task (sample (slow-law started release seen) :id :s)))]
              (is (wait-for started 10000))
              (let [child (spindel/fork! w)]
                (testing "the fork's copy of the site fails with ::forked; the draw stays the parent's"
                  (is (= ::forked (try (spindel/value (spindel/in-world child slow) 5000 ::timeout)
                                       (catch Exception e
                                         (if (some #(= ::spindel/forked (:type (ex-data %)))
                                                   (take-while some? (iterate ex-cause e)))
                                           ::forked
                                           e))))))
                (spindel/release-world! child)
                (is (spindel/await-complete child 10000 false) "the fork ends without the draw"))
              (open! release)
              (is (= :answer (spindel/value slow 5000 ::timeout)) "the draw resumes its own world"))))

;; Under inference the inference draws: the external path is forward
;; simulation's. The two-turn model of `law-identity-test`, with slow laws.
(defn- turn-1 [] (dist/generative [:turn-1] #(if (< (rand) 0.5) :a :b) {:external? true}))
(defn- turn-2 [t1] (dist/generative [:turn-2 t1] #(if (= :a t1) :x (if (< (rand) 0.5) :x :y)) {:external? true}))

(defn- two-turns []
  (task
   (let [t1 (sample (turn-1) :id :t1)
         t2 (sample (turn-2 t1) :id :t2)]
     (factor (if (= :y t2) (Math/log 4.0) 0.0))
     [t1 t2])))

(deftest under-inference-a-slow-law-is-drawn-as-any-law
  (doseq [[opts seed] [[{:method :smc :particles 2000} 1]
                       [{:method :mh :iterations 3000 :chains 1 :burn 200} 2]]]
    (testing (:method opts)
      (let [p (b/w-distribution identity (b/weighted-values (b/run-infer seed #(infer/infer two-turns opts))))]
        (is (zero? (get p [:a :y] 0.0)))
        (is (< (Math/abs (- (/ 1.0 1.75) (get p [:b :y] 0.0))) 0.07) (str p)))))
  (testing "forward simulation"
    (in-world [w]
              (is (contains? #{[:a :x] [:b :x] [:b :y]} (spindel/with-world w (spindel/value (two-turns) 10000 ::timeout)))))))
