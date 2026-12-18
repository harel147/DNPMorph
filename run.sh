#!/usr/bin/env bash
# Morph the two bundled AFHQ pairs with the main setting (DNPMorph-150). Results go to results/<pair>/.
# For DNPMorph-50: bash run.sh --dense_steps 50
set -euo pipefail
cd "$(dirname "$0")"

python morph.py --image_a data/afhq/pair011_0.png --image_b data/afhq/pair011_1.png \
    --prompt_a "a photo of a cat" --prompt_b "a photo of a dog" --out_dir results/afhq_pair011 "$@"

python morph.py --image_a data/afhq/pair029_0.png --image_b data/afhq/pair029_1.png \
    --prompt_a "a photo of a cat" --prompt_b "a photo of a cat" --out_dir results/afhq_pair029 "$@"
