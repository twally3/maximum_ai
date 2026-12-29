#!/bin/sh
# Run from the project root. Use the same full-precision edit input in every mode.
set -eu
binary=${BINARY:-target/release/qwen_image}
root=outputs/qwen_image/quality
red='A red ceramic teapot on a wooden table, soft window light, photograph.'
lake='A cinematic panoramic photograph of a small red fishing boat on a turquoise alpine lake at dawn, a weathered wooden jetty in the foreground, snow-covered mountains in the distance catching orange morning light, a thin layer of mist above the water, crisp natural textures.'
edit='Change the red ceramic teapot to bright blue. Keep everything else unchanged.'
run() {
    mode=$1
    model=$2
    dir=$root/$mode/$model
    mkdir -p "$dir"
    set -- --local-files-only --model "$model" --session
    cache=
    case "$mode" in
        bf16) ;;
        q8|q4) set -- "$@" --weights "$mode" ;;
        light|balanced|taylor) cache=",\"cache\":\"$mode\"" ;;
        *) echo "Unknown mode $mode" >&2; exit 2;;
    esac
    {
        # Prime the model and graphs. For base, two steps suffice for warmup.
        echo "{\"prompt\":\"$red\",\"size\":\"512x512\",\"steps\":2,\"output\":\"$dir/warmup.png\"$cache}"
        echo "{\"prompt\":\"$red\",\"size\":\"512x512\",\"seed\":42,\"output\":\"$dir/teapot.png\"$cache}"
        if [ "$model" = turbo ]; then
            echo "{\"prompt\":\"$lake\",\"size\":\"640x384\",\"seed\":123,\"output\":\"$dir/lake.png\"$cache}"
            echo "{\"prompt\":\"$edit\",\"images\":[\"$root/bf16/turbo/teapot.png\"],\"resolution\":512,\"seed\":42,\"output\":\"$dir/edit.png\"$cache}"
        fi
    } >"$dir/jobs.jsonl"
    echo "$mode $model"
    MEM=1 "$binary" "$@" <"$dir/jobs.jsonl" >"$dir/times.jsonl" 2>"$dir/run.log" || {
        tail -c 1200 "$dir/run.log" >&2; exit 1
    }
    cat "$dir/times.jsonl"
    test "$(grep -c '"ok":true' "$dir/times.jsonl")" -eq "$(wc -l <"$dir/jobs.jsonl")"
}
# Optional whole-process runs to compare approximation modes at native 2K.
if [ "${1:-}" = wide ]; then
    shift
    if [ "$#" = 0 ]; then set -- bf16 balanced taylor merge taylor-merge; fi
    for mode do
        attention=full
        case "$mode" in
            bf16) policy=off ;;
            light|balanced|taylor) policy=$mode ;;
            merge) policy=off; attention=merge ;;
            taylor-merge) policy=taylor; attention=merge ;;
            *) echo "Expected bf16, light, balanced, taylor, merge or taylor-merge" >&2; exit 2 ;;
        esac
        dir=$root/$mode/turbo
        mkdir -p "$dir"
        /usr/bin/time -p "$binary" --local-files-only --model turbo --cache "$policy" --attention "$attention" --seed 42 \
            --ratio 16:9 --prompt "$lake" --output "$dir/wide.png" 2>"$dir/wide.log"
        grep -E '^(Run |real )' "$dir/wide.log"
    done
    exit 0
fi
if [ "$#" = 0 ]; then set -- bf16 q8 q4 light balanced taylor; fi
for mode do
    run "$mode" turbo
    run "$mode" base
done
