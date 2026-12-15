(ns org.replikativ.foerster.ordered-warmup-test
  (:require [clojure.test :refer [deftest is]]
            [org.replikativ.foerster.ordered.warmup :as warm]))

(defn draws [seed]
  (let [rng (java.util.Random. (long seed))]
    (vec (repeatedly 128 #(vector (.nextGaussian rng) (.nextGaussian rng))))))

(defn rejection [f]
  (try (f) nil (catch clojure.lang.ExceptionInfo e (:reason (ex-data e)))))

(deftest selection-freezes-and-discards-pilots
  (let [calls (atom [])
        cheap (Object.)
        costly (Object.)
        run (fn [k seed]
              (swap! calls conj [k seed])
              {:seconds (if (identical? cheap k) 1.0 5.0) :draws (draws seed)})
        result (warm/select-kernel [[:slow costly] [:fast cheap]] [1 2] 8 run)]
    (is (= [[costly 1] [cheap 1] [cheap 2] [costly 2]] @calls))
    (is (identical? cheap (:kernel result)))
    (is (= :fast (:id result)))
    (is (= #{:id :kernel :reports} (set (keys result))))
    (is (every? #(= 256 (:draws %)) (:reports result)))))

(deftest stuck-coordinate-and-malformed-pilots
  (let [bad (fn [_ seed] {:seconds 0.01 :draws (mapv #(assoc % 1 0.0) (draws seed))})
        good (fn [_ seed] {:seconds 1.0 :draws (draws seed)})
        select (fn [ids seeds run] (warm/select-kernel ids seeds 8 run))]
    (is (= :stuck (rejection #(select [[:a 1]] [1 2] bad))))
    (is (= :good (:id (select [[:bad bad] [:good good]] [1 2] (fn [f seed] (f nil seed))))))
    (is (= :invalid-design (rejection #(select [[:a 1] [:a 2]] [1 2] good))))
    (is (= :invalid-design (rejection #(select [[:a 1]] [2 2] good))))
    (doseq [mutation [#(assoc % :seconds 0)
                      #(assoc-in % [:draws 0 0] ##NaN)
                      #(assoc-in % [:draws 0] [1.0])
                      #(update % :draws pop)]]
      (is (= :invalid-pilot (rejection #(select [[:a 1]] [1 2] (comp mutation good))))))))
