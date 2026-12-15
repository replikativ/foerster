(ns org.replikativ.foerster.ordered.math
  "Interpreter support for resolved java.lang.Math calls. The source
  compiler can select overloads. Ordered execution requires a unique
  all-double signature until the IR carries primitive operand types."
  (:require [org.replikativ.foerster.analysis.fold :as fold]))

(def ^:private scalar-methods
  (into {}
        (for [[[q arity] [^java.lang.reflect.Method method & others]]
              (group-by (fn [^java.lang.reflect.Method m]
                          [(symbol "java.lang.Math" (.getName m)) (.getParameterCount m)])
                        (.getDeclaredMethods java.lang.Math))
              :when (and (empty? others) (fold/math-call? q arity)
                         (java.lang.reflect.Modifier/isPublic (.getModifiers method))
                         (java.lang.reflect.Modifier/isStatic (.getModifiers method))
                         (= Double/TYPE (.getReturnType method))
                         (every? #(= Double/TYPE %) (.getParameterTypes method)))]
          [[q arity] method])))

(defn operation [q arity]
  (when (= "java.lang.Math" (namespace q))
    (get scalar-methods [q arity])))
