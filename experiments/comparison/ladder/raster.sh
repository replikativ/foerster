#!/usr/bin/env bash
set -eu
exec clojure -J-Xmx3g -J-XX:ActiveProcessorCount=4 -J-Xss8m -J--enable-native-access=ALL-UNNAMED \
  -J--add-modules=jdk.incubator.vector -J-XX:ReservedCodeCacheSize=512m \
  -Sdeps '{:paths ["src" "test"] :deps {org.replikativ/foerster-raster
            {:mvn/version "0.1.15" :exclusions [org.replikativ/foerster]}}}' \
  -M:changepoint-bench -i experiments/comparison/ladder/raster.clj -m comparison.raster-ladder "$@"
