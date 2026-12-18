# DNPMorph: Direct Noise-Path Optimization for Smooth and Consistent Diffusion Morphing

**ICLR 2027**

Harel Mendelman<sup>†</sup>, Or Ronai<sup>†</sup>, Ronen Talmon, Tomer Michaeli  
Viterbi Faculty of Electrical and Computer Engineering, Technion · <sup>†</sup> Equal contribution

[Project page](https://orronai.github.io/DNPMorph/) · [Paper](<<TODO_PAPER_URL>>) · [arXiv](<<TODO_ARXIV_URL>>)

![DNPMorph teaser](assets/teaser.jpg)

DNPMorph morphs between two images with a pretrained diffusion model by directly optimizing the noise latents of the
morph path, so that the decoded frames minimize path-smoothness losses (LPIPS and DINOv2 path lengths, and the LPIPS
path-distance variance). The path is initialized by SLERP between the DDIM-inverted endpoint noises and refined
coarse-to-fine; gradients flow through the VAE decoder and the losses but not through the diffusion sampling chain.

## Setup

```bash
conda create -n dnpmorph python=3.10 -y
conda activate dnpmorph
pip install -r requirements.txt
```

A CUDA GPU with at least 40 GB of memory is required (peak 35.9 GB). The Stable Diffusion 2.1-base (from a pinned
mirror, as the original repository is no longer available), DINOv2 and LPIPS weights are downloaded on the first run.

## Quick start

```bash
bash run.sh
```

This morphs the two bundled AFHQ pairs in `data/afhq` and writes the 17 frames (`frame_000.png` … `frame_016.png`;
the first and last are the inputs) and a `strip.png` of each morph to `results/`. One pair takes about 45 minutes on
an A100.

## Your own images

```bash
python morph.py --image_a A.png --image_b B.png \
    --prompt_a "a photo of a cat" --prompt_b "a photo of a dog" --out_dir results/my_pair
```

Images are resized to 512×512; each prompt is a short caption of its image.

## Settings

`config.yaml` contains the main setting of the paper, DNPMorph-150 (150 dense-stage steps).
`--dense_steps 50` gives DNPMorph-50 (about 20 minutes per pair).

## Citation

```bibtex
@inproceedings{mendelman2027dnpmorph,
  title     = {{DNPMorph}: Direct Noise-Path Optimization for Smooth and Consistent Diffusion Morphing},
  author    = {Mendelman, Harel and Ronai, Or and Talmon, Ronen and Michaeli, Tomer},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License

The code is released under the [MIT License](LICENSE). The bundled AFHQ images are under CC BY-NC 4.0
(see [data/afhq/README.md](data/afhq/README.md)), and the Stable Diffusion 2.1 weights under the
CreativeML Open RAIL++-M License. The teaser shows DNPMorph results on an AFHQ pair and a MorphBench pair.

## Acknowledgements

The diffusion pipeline wrapper builds on the code of
[Probability Density Geodesics in Image Diffusion Latent Space](https://arxiv.org/abs/2504.06675) (Yu et al., CVPR 2025).
