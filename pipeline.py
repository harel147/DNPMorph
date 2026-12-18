"""Stable Diffusion 2.1-base wrapper: image <-> latent, text embedding and DDIM inversion.

Adapted from the code of Yu et al., Probability Density Geodesics in Image Diffusion Latent Space (CVPR 2025).
"""

import numpy as np
import torch
from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
from PIL import Image
from tqdm import tqdm
from transformers import CLIPImageProcessor, CLIPTextModel, CLIPTokenizer, CLIPVisionModelWithProjection

# Mirror of stabilityai/stable-diffusion-2-1-base (the original repository is no longer available).
MODEL_ID = 'Manojb/stable-diffusion-2-1-base'
MODEL_REVISION = '0094d483a120f3f33dafbd187ea4aa60d10de75c'
NUM_INFERENCE_STEPS = 50


def load_image(img: Image.Image, device, resize_dims=(512, 512)) -> torch.Tensor:
    """PIL image -> (1, 3, 512, 512) tensor in [-1, 1]."""
    img = img.convert("RGB")
    img = img.resize(resize_dims)
    img = 2.0 * np.array(img).astype(np.float32) / 255.0 - 1.0
    img = torch.from_numpy(img).unsqueeze(0).permute(0, 3, 1, 2).to(device)
    return img


def output_image(img: torch.Tensor) -> Image.Image:
    """(1, 3, 512, 512) tensor in [-1, 1] -> PIL image."""
    img = img.squeeze(0).permute(1, 2, 0).cpu().numpy()
    img = (img + 1.0) / 2.0
    img = np.clip(img, 0.0, 1.0)
    img = (255 * img).astype(np.uint8)
    return Image.fromarray(img)


def norm_fix(x: torch.Tensor, m) -> torch.Tensor:
    """Rescale x to norm m."""
    return m * x / torch.norm(x)


class SimpleDiffusionPipeline(StableDiffusionPipeline):
    """Stable Diffusion pipeline with the single-latent helpers used by DNPMorph."""

    def __init__(self,
                 vae: AutoencoderKL,
                 text_encoder: CLIPTextModel,
                 tokenizer: CLIPTokenizer,
                 unet: UNet2DConditionModel,
                 scheduler: DDIMScheduler,
                 safety_checker: StableDiffusionSafetyChecker,
                 feature_extractor: CLIPImageProcessor,
                 image_encoder: CLIPVisionModelWithProjection = None,
                 requires_safety_checker: bool = True):
        super().__init__(vae, text_encoder, tokenizer, unet, scheduler, safety_checker, feature_extractor,
                         image_encoder, requires_safety_checker)
        self.generator = torch.Generator(device=self.device)

    def img2latent(self, image: Image.Image) -> torch.Tensor:
        img_tensor = load_image(image, self.device)
        latent = self.vae.config.scaling_factor * self.vae.encode(img_tensor)['latent_dist'].mean
        return latent

    def latent2img(self, latent: torch.Tensor) -> Image.Image:
        latent = 1 / self.vae.config.scaling_factor * latent
        img_tensor = self.vae.decode(latent)['sample']
        img = output_image(img_tensor)
        return img

    def prompt2embed(self, prompt_text: str) -> torch.Tensor:
        token = self.tokenizer(prompt_text, max_length=self.tokenizer.model_max_length,
                               return_tensors="pt", padding="max_length", truncation=True).input_ids
        prompt_embed = self.text_encoder(token.to(self.device))[0]
        return prompt_embed

    def latent_forward_inversion(self, latent, prompt_embed, noise_level=1, guidance_scale=0):
        """DDIM inversion of a clean latent to the given noise level."""
        assert (guidance_scale > 0 and prompt_embed.shape[0] == 2 * latent.shape[0]) \
            or (guidance_scale == 0 and prompt_embed.shape[0] == latent.shape[0])
        time_steps = self.get_t(noise_level)
        time_steps = reversed(time_steps)
        for t in tqdm(time_steps):
            t_prev = max((t - self.scheduler.config.num_train_timesteps // self.scheduler.num_inference_steps), 0)
            alpha_prod_t_prev = self.scheduler.alphas_cumprod[t_prev]
            alpha_prod_t = self.scheduler.alphas_cumprod[t]
            if guidance_scale > 0:
                epsilon = self.noise_pred_cfg(latent, t, prompt_embed, guidance_scale=guidance_scale)
            else:
                epsilon = self.noise_pred(latent, t, prompt_embed)
            x0 = (latent - (1 - alpha_prod_t_prev) ** 0.5 * epsilon) / (alpha_prod_t_prev ** 0.5)
            latent = alpha_prod_t ** 0.5 * x0 + (1 - alpha_prod_t) ** 0.5 * epsilon
        return latent

    def noise_pred_cfg(self, latent, t, prompt_embed, guidance_scale=0.5):
        """Noise prediction with classifier-free guidance; prompt_embed = [uncond, cond]."""
        latent_model_input = torch.cat([latent] * 2)
        noise_pred = self.unet(latent_model_input, t, encoder_hidden_states=prompt_embed).sample
        noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)
        return noise_pred

    def noise_pred(self, latent, t, prompt_embed):
        return self.unet(latent, t, encoder_hidden_states=prompt_embed).sample

    def get_t(self, noise_level, return_single=False):
        """Timesteps from the given noise level (1.0 = pure noise) down to 0."""
        if noise_level == 0:
            if return_single:
                return torch.tensor(0, device=self.device)
            return torch.tensor([], device=self.device)
        time_steps = self.scheduler.timesteps
        time_stamp = max(int(len(time_steps) * noise_level), 1)
        t = time_steps[-time_stamp]
        if return_single:
            return t
        return time_steps[-time_stamp:]


def load_pipe(device='cuda') -> SimpleDiffusionPipeline:
    scheduler = DDIMScheduler.from_pretrained(MODEL_ID, subfolder='scheduler', revision=MODEL_REVISION)
    pipe = SimpleDiffusionPipeline.from_pretrained(MODEL_ID, scheduler=scheduler, torch_dtype=torch.float32,
                                                   revision=MODEL_REVISION)
    pipe.scheduler.set_timesteps(NUM_INFERENCE_STEPS)
    pipe.to(device)
    pipe.unet.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    pipe.vae.requires_grad_(False)
    return pipe
