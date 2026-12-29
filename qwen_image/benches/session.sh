#!/bin/sh
# Run from the project root after the baseline square and edit jobs.
set -eu
binary=$1
model=models/Qwen--Qwen-Image-2.1-Turbo/fc13ba1986fcb905854dc8de2f52eee395f49b5b
test -f "$model/revision.txt" || { echo "Cache Turbo first" >&2; exit 1; }
mode=$2
out=$3
ref=outputs/qwen_image/compare/before
test -f "$ref/square.png" && test -f "$ref/edit.png" || exit 1
mkdir -p "$out"
# Keep JSON strings simple by using fixed, relative input and output paths.
case "$out" in *[!a-zA-Z0-9_./-]*) echo "Use a simple output path" >&2; exit 1;; esac
red='A red ceramic teapot on a wooden table, soft window light, photograph.'
blue='Change the red ceramic teapot to bright blue. Keep everything else unchanged.'
pair='Two ceramic teapots, one red on the left and one blue on the right, sitting on the same kitchen table.'
case "$mode" in
    separate)
        "$binary" --model "$model" --seed 42 --prompt "$red" --size 512x512 --output "$out/a.png"
        "$binary" --model "$model" --seed 42 --prompt "$blue" --resolution 512 --image "$ref/square.png" --output "$out/b.png"
        "$binary" --model "$model" --seed 123 --prompt "$pair" --resolution 384 --size 640x384 --image "$ref/square.png" --image "$ref/edit.png" --output "$out/c.png"
        ;;
    session)
        "$binary" --model "$model" --session >"$out/responses.jsonl" <<EOF
{"prompt":"$red","seed":42,"size":"512x512","output":"$out/a.png"}
{"prompt":"$blue","seed":42,"resolution":512,"images":["$ref/square.png"],"output":"$out/b.png"}
{"prompt":"$pair","seed":123,"resolution":384,"size":"640x384","images":["$ref/square.png","$ref/edit.png"],"output":"$out/c.png"}
EOF
        cat "$out/responses.jsonl"
        test "$(grep -c '"ok":true' "$out/responses.jsonl")" -eq 3
        ;;
    *) echo "Expected separate or session" >&2; exit 2;;
esac
