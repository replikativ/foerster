(ns org.replikativ.foerster.ordered.language
  "The executable fragment of resolved ModelCore and its ordered normal form.
  Unsupported source stays with Spindel. IDs are local to one definition."
  (:require [pattern.nanopass.dialect :as dialect :refer [def-dialect]]
            [org.replikativ.foerster.runtime.region :as region]))

(defn- local? [x] (or (nat-int? x) (simple-symbol? x)))
(defn- target? [x] (and (vector? x) (qualified-symbol? (first x)) (nil? (nth x 2 nil))))

(def-dialect ModelCore
  (terminals [id nat-int?] [name local?] [sym symbol?] [q qualified-symbol?]
             [target target?] [lit region/inert?] [flag boolean?] [site map?])
  (Expr [e :enforce]
        [:literal ?lit]
        [:ref ?name]
        [:do nil [(?:* e)]]
        [:let [(?:* [?id ?sym ?e:init])] ?e:body]
        [:loop [(?:* [?id ?sym ?e:init])] ?e:body]
        [:recur nil [(?:* e)]]
        [:if ?flag [?e:test ?e:yes ?e:no]]
        [:effect ?q [(?:* e)]]
        [:math ?q [(?:* e)]]
        [:call ?target [(?:* e)]]
        [:constructor ?q [(?:* e)]]
        [:vector nil [(?:* e)]]
        [:site ?site [?e:law [(?:* e:arg)]]])
  (entry Expr))

(defmacro ^:private ordered-dialect [dialect-name & site-ops]
  ;; Generate both full recursive grammars. A branch always contains
  ;; blocks of the same language as its parent, including score-only ops.
  (list 'def-dialect dialect-name
        '(terminals [id nat-int?] [q qualified-symbol?] [lit region/inert?] [loc map?])
        '(Operand [a :enforce] [:lit ?lit] [:arg ?id] [:use ?id])
        (concat '(Op [o :enforce]
                     [:call ?q [(?:* a)]]
                     [:vector [(?:* a)]]
                     [:branch ?a ?b:yes ?b:no]
                     [:loop [(?:* [?id ?a:init])] ?b:body])
                site-ops)
        '(Step [s :enforce] [:bind ?id ?o])
        '(Exit [x :enforce] [:return ?a] [:again [(?:* a)]])
        '(Block [b :enforce] [:block [(?:* s)] ?x])
        '(entry Block)))

(ordered-dialect EffectANF
                 [:effect ?q [(?:* a)]])

(ordered-dialect ModelANF
                 [:law ?q [(?:* a)]]
                 [:factor ?loc ?a]
                 [:sample ?loc ?a:law ?a:address]
                 [:observe ?loc ?a:law ?a:address ?a:value])

(ordered-dialect ScoreANF
                 [:law ?q [(?:* a)]]
                 [:factor ?loc ?a]
                 [:lookup ?a:address]
                 [:logpdf ?loc ?a:law ?a:address ?a:value]
                 [:integrate ?loc ?a:law ?a:address])

(defn check! [language form]
  (when-not (dialect/valid? language form)
    (throw (ex-info "Outside the ordered model dialect"
                    {:reason :invalid-syntax :details (dialect/validate language form)})))
  form)
