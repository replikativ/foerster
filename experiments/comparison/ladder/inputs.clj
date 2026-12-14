(ns comparison.ladder-inputs
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]))

(defn read-cases [path]
  (let [data (java.nio.file.Files/readAllBytes (.toPath (io/file path)))
        digest (.digest (java.security.MessageDigest/getInstance "SHA-256") data)
        sha (apply str (map #(format "%02x" (bit-and 255 %)) digest))]
    (mapv #(assoc % :fixture_sha256 sha)
          (json/read-str (String. data "UTF-8") :key-fn keyword))))
