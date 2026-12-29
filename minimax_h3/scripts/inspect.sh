#!/bin/sh
# Run from the project root. Pass one or more MP4s from minimax_h3/scripts/benchmark.sh.
set -eu
cd "$(dirname "$0")/../.."
mkdir -p target
clang -O2 -Wno-deprecated-declarations -fobjc-arc minimax_h3/scripts/inspect.m minimax_h3/src/apple.m \
    -framework AVFoundation -framework CoreMedia -framework CoreVideo -framework Foundation \
    -framework Metal -framework MetalPerformanceShaders -framework MetalPerformanceShadersGraph \
    -framework ImageIO -framework CoreGraphics -framework CoreFoundation -o target/h3-inspect
for clip do
    if [ -n "${H3_COMPARE_DIR:-}" ]; then
        target/h3-inspect "$clip" "${clip%.mp4}-sheet.png" "$H3_COMPARE_DIR/${clip##*/}"
    else
        target/h3-inspect "$clip" "${clip%.mp4}-sheet.png"
    fi
done
