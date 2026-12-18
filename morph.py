"""Morph two images with DNPMorph.

Example:
    python morph.py --image_a data/afhq/pair011_0.png --image_b data/afhq/pair011_1.png \
        --prompt_a "a photo of a cat" --prompt_b "a photo of a dog" --out_dir results/afhq_pair011
"""

import argparse
import os

import numpy as np
import torch
import yaml

from dnpmorph import DNPMorph
from pipeline import load_pipe


def main():
    parser = argparse.ArgumentParser(description='DNPMorph: morph image A into image B.')
    parser.add_argument('--image_a', required=True, help='first endpoint image (resized to 512x512)')
    parser.add_argument('--image_b', required=True, help='second endpoint image (resized to 512x512)')
    parser.add_argument('--prompt_a', required=True, help='text prompt describing image A')
    parser.add_argument('--prompt_b', required=True, help='text prompt describing image B')
    parser.add_argument('--out_dir', required=True, help='output folder for the 17 frames')
    parser.add_argument('--config', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.yaml'),
                        help='YAML config (default: config.yaml next to this script)')
    parser.add_argument('--dense_steps', type=int, default=None,
                        help='dense-stage steps: 150 (DNPMorph-150, default) or 50 (DNPMorph-50)')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.dense_steps is not None:
        cfg['dense_steps'] = args.dense_steps

    if not torch.cuda.is_available():
        raise RuntimeError('DNPMorph requires a CUDA GPU.')
    pipe = load_pipe('cuda')

    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])

    DNPMorph(pipe, cfg).run(args.image_a, args.image_b, args.prompt_a, args.prompt_b, args.out_dir)


if __name__ == '__main__':
    main()
