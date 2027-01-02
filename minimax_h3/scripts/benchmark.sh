#!/bin/sh
# Match the CLI schedule. Run each size in a separate process.
set -eu
cd "$(dirname "$0")/../.."
case $(uname -s) in
    Linux)
        cargo build --release --offline --locked -p minimax_h3 --no-default-features --features cuda
        extension=avi
        time_flag=-v
        ;;
    *)
        cargo build --release --offline --locked -p minimax_h3
        extension=mp4
        time_flag=-l
        ;;
esac
case ${H3_ADAPTER:-} in
    '') points=50 ;;
    turbo-4) points=5 ;;
    turbo-8|pdd) points=9 ;;
    *) echo 'Use H3_ADAPTER=turbo-4, turbo-8 or pdd' >&2; exit 2 ;;
esac
dir=${H3_OUTPUT:-outputs/h3/${H3_ADAPTER:-resolutions}}
mkdir -p "$dir"
prompt='A close-up of a bright red steam locomotive moving past the camera, white steam billowing against a blue sky. The wheels clatter rhythmically and the whistle blows. Cinematic footage in bright daylight.'
if [ "$#" = 0 ]; then
    echo "Specify at least one canvas, e.g. 320x192. A full-size render can take hours." >&2
    exit 2
fi
generate() {
    if [ -n "${H3_ADAPTER:-}" ]; then set -- "$@" --adapter "$H3_ADAPTER"; fi
    LC_ALL=C MEM=1 /usr/bin/time "$time_flag" target/release/minimax_h3 t2va --local-files-only "$@"
}
for size do
    out="$dir/$size"
    if [ -f "$out.$extension" ]; then echo "Already exists: $out.$extension" >&2; exit 1; fi
    echo "$(date) $size ${H3_ADAPTER:-base} seed ${H3_SEED:-86} schedule points ${H3_STEPS:-$points} cache threshold ${H3_CACHE_THRESHOLD:-0}"
    generate --width "${size%x*}" --height "${size#*x}" \
        --frames "${H3_FRAMES:-120}" --steps "${H3_STEPS:-$points}" --seed "${H3_SEED:-86}" --cache-threshold "${H3_CACHE_THRESHOLD:-0}" \
        --prompt "$prompt" --output "$out.$extension" >"$out.log" 2>&1 || {
        tail -40 "$out.log" >&2; exit 1;
    }
    # GNU time -v reports m:ss or h:mm:ss. BSD time -l reports seconds.
    awk '
        /^Checkpoint preparation and verification took / { print }
        /^Wrote / { print "Generation and export", $NF }
        /Elapsed \(wall clock\) time/ { print "Process wall time", $NF }
        $2 == "real" { print "Process wall time", $1 "s" }
        /Maximum resident set size \(kbytes\)/ { print "Peak host RSS", $NF, "KiB" }
        /maximum resident set size/ { print "Peak host RSS", $1, "bytes" }
        /peak memory footprint/ { print }
    ' "$out.log"
done
