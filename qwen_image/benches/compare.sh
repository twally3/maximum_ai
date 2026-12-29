#!/bin/sh
# Run sequentially so the two builds never contend for GPU resources.
set -eu
out=$1
binary=$2
model=models/Qwen--Qwen-Image-2.1-Turbo/fc13ba1986fcb905854dc8de2f52eee395f49b5b
test -f "$model/revision.txt" || { echo "Cache Turbo first" >&2; exit 1; }
shift 2
mkdir -p "$out"
run_case() {
    label=$1
    shift
    echo "Benchmarking $label"
    /usr/bin/time -p "$binary" --seed 42 --output "$out/$label.png" "$@" 2>"$out/$label.log" || {
        cat "$out/$label.log"
        exit 1
    }
    grep -E '^(Run |real |Wrote )' "$out/$label.log"
}
for job do
    case "$job" in
        square) run_case square --model "$model" --size 512x512 --repeat 3 --prompt 'A red ceramic teapot on a wooden table, soft window light, photograph.' ;;
        edit) run_case edit --model "$model" --resolution 512 --image "${REFERENCE:-$out/square.png}" --prompt 'Change the red ceramic teapot to bright blue. Keep everything else unchanged.' ;;
        long) run_case long --model "$model" --resolution 1024 --size 512x512 --image outputs/qwen_image/compare/before/square.png --image outputs/qwen_image/compare/before/edit.png --prompt 'Photograph the red and blue ceramic teapots together on a wooden table.' ;;
        wide) run_case wide --model "$model" --ratio 16:9 --prompt 'A cinematic panoramic photograph of a small red fishing boat on a turquoise alpine lake at dawn, a weathered wooden jetty in the foreground, snow-covered mountains in the distance catching orange morning light, a thin layer of mist above the water, crisp natural textures.' ;;
        *) echo "Unknown job $job" >&2; exit 2 ;;
    esac
done
