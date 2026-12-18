(ns org.replikativ.foerster.analysis.fold
  "Partial evaluation of closed operations. This pass receives inert
  constants only. It never resolves a Var or reflects on a model call.")

(defn math-call?
  "Static Math signatures that can remain in generated code. Overload
  selection stays with the host compiler."
  [f arity]
  (and (qualified-symbol? f) (#{"Math" "java.lang.Math"} (namespace f))
       (case arity
         1 (#{"abs" "acos" "asin" "atan" "cbrt" "ceil" "cos" "cosh" "exp" "expm1"
              "floor" "log" "log10" "log1p" "rint" "round" "signum" "sin" "sinh"
              "sqrt" "tan" "tanh" "toDegrees" "toRadians" "ulp"} (name f))
         2 (#{"atan2" "copySign" "hypot" "max" "min" "pow"} (name f))
         false)))

(defn- intrinsic
  "Return [value] (including nil or false), nil for a residual call, or
  ::failed for an invalid constant expression. Match arity before applying
  an intrinsic. Calls outside this small language stay symbolic."
  [op args]
  (if (= op 'clojure.core/vector)
    [args]
    (let [[x y z] args]
      (try
        (case (count args)
          1 (case op
              clojure.core/inc [(inc x)]
              clojure.core/dec [(dec x)]
              clojure.core/- [(- x)]
              clojure.core/abs [(abs x)]
              clojure.core/double [(double x)]
              clojure.core/long [(long x)]
              clojure.core/int [(int x)]
              clojure.core/float [(float x)]
              clojure.core/zero? [(zero? x)]
              clojure.core/pos? [(pos? x)]
              clojure.core/neg? [(neg? x)]
              clojure.core/not [(if x false true)]
              clojure.core/count [(count x)]
              clojure.core/first [(clojure.lang.RT/first x)]
              clojure.core/second [(clojure.lang.RT/second x)]
              clojure.core/identity [x]
              nil)
          2 (case op
              clojure.core/+ [(+ x y)]
              clojure.core/- [(- x y)]
              clojure.core/* [(* x y)]
              clojure.core// [(/ x y)]
              clojure.core/min [(min x y)]
              clojure.core/max [(max x y)]
              clojure.core/< [(< x y)]
              clojure.core/> [(> x y)]
              clojure.core/<= [(<= x y)]
              clojure.core/>= [(>= x y)]
              clojure.core/= [(= x y)]
              clojure.core/not= [(if (= x y) false true)]
              clojure.core/nth [(nth x y)]
              clojure.core/get [(get x y)]
              clojure.core/conj [(clojure.lang.RT/conj x y)]
              nil)
          3 (case op
              clojure.core/nth [(nth x y z)]
              clojure.core/get [(get x y z)]
              clojure.core/assoc [(clojure.lang.RT/assoc x y z)]
              nil)
          nil)
        (catch Exception _ ::failed)))))

(defn ^:no-doc representation-sensitive? [x]
  (and (or (instance? Double x) (instance? Float x))
       (let [d (double x)]
         (or (Double/isNaN d)
             (= Long/MIN_VALUE (Double/doubleToRawLongBits d))))))

(defn evaluate
  "Boxed equality and arithmetic may disagree with primitive operations
  on NaN and negative zero. Without operand type evidence leave these
  calls unresolved and tell static backends to decline."
  [op args]
  (if (some representation-sensitive? args)
    ::ambiguous
    (intrinsic op args)))
