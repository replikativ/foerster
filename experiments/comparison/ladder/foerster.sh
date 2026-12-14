#!/usr/bin/env bash
set -eu
exec clojure -J-Xmx3g -J-XX:ActiveProcessorCount=4 -Sdeps '{:paths ["src" "test"]}' \
  -M:changepoint-bench -i experiments/comparison/ladder/foerster.clj -m comparison.ladder "$@"
