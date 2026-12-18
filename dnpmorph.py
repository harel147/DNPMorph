"""DNPMorph: direct noise-path optimization for diffusion morphing.

For one image pair (paper Sec. 3-4 and App. C):
  1. Textual inversion of both endpoints; frame i is conditioned on the linear interpolation of the two embeddings.
  2. DDIM inversion of both endpoints to pure noise; SLERP between the two noises gives the initial 17-frame path.
  3. Coarse-to-fine optimization of the interior noise latents: a sparse stage on frames {4, 8, 12}, densification by
     SLERP within the optimized segments, and a dense stage on frames 1..15. Each step denoises the path without
     gradients (the diffusion map is treated as a black box), decodes it with gradients, and applies the gradient of
     the loss w.r.t. the clean latents to the noise latents (the surrogate direction of Eq. 6), updated with Adam.
  4. Final generation of all frames with 50-step DDIM (the endpoint frames are the input images).
"""

import gc
import os

import lpips
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoModel

from pipeline import norm_fix
from text_inversion import TextInversion

NUM_FRAMES = 17
GUIDANCE_SCALE = 1.0  # CFG formula at scale 1.0, i.e. the conditional prediction (no guidance)
ETA = 0.0             # deterministic DDIM
DINO_MODEL = 'facebook/dinov2-base'
DINO_REVISION = 'f9e44c814b77203eaa57a6bdbbd535f21ede1415'
DINO_INPUT_SIZE = 224
# Coarse-to-fine schedule (paper Sec. 4.2): *_OPTIMIZE are the optimized frames (G_1, G_2 in the paper) and
# *_SUPPORT the frames whose consecutive pairs enter the loss (P_1, P_2). Between the stages, the remaining
# frames are initialized by SLERP within the segments of the sparse stage.
SPARSE_OPTIMIZE = [4, 8, 12]
SPARSE_SUPPORT = [0, 4, 8, 12, 16]
DENSIFY_FRAMES = [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15]
DENSIFY_SEGMENTS = [(0, 4), (4, 8), (8, 12), (12, 16)]
DENSE_OPTIMIZE = list(range(1, NUM_FRAMES - 1))
DENSE_SUPPORT = list(range(NUM_FRAMES))


def _freeze_module(module: torch.nn.Module) -> None:
    module.eval()
    for p in module.parameters():
        p.requires_grad_(False)


def slerp(p0: torch.Tensor, p1: torch.Tensor, t: float) -> torch.Tensor:
    """Spherical linear interpolation between two flat tensors."""
    if t <= 0.0:
        return p0.clone()
    if t >= 1.0:
        return p1.clone()
    n0, n1 = torch.norm(p0), torch.norm(p1)
    if n0 < 1e-8 or n1 < 1e-8:
        return (1.0 - t) * p0 + t * p1
    p0h, p1h = p0 / n0, p1 / n1
    dot = torch.clamp(torch.dot(p0h, p1h), -1.0, 1.0)
    theta = torch.acos(dot)
    if theta.abs() < 1e-6:
        result = (1.0 - t) * p0 + t * p1
        mag = (1.0 - t) * n0 + t * n1
        rn = torch.norm(result)
        return result * mag / rn if rn > 1e-8 else result
    st = torch.sin(theta)
    out = (torch.sin((1.0 - t) * theta) / st) * p0 + (torch.sin(t * theta) / st) * p1
    mag = (1.0 - t) * n0 + t * n1
    rn = torch.norm(out)
    if rn > 1e-8:
        out = out * mag / rn
    return out


def make_strip(images: list, tile_size: int = 256) -> Image.Image:
    strip = Image.new('RGB', (tile_size * len(images), tile_size))
    for i, img in enumerate(images):
        strip.paste(img.resize((tile_size, tile_size), Image.BILINEAR), (i * tile_size, 0))
    return strip


class DNPMorph:
    def __init__(self, pipe, cfg: dict):
        self.pipe = pipe
        self.device = str(pipe.device)

        # Textual inversion
        self.text_inv = TextInversion(pipe, ti_lr=cfg['ti_lr'], ti_steps=cfg['ti_steps'],
                                      ti_batch_size=cfg['ti_batch_size'])

        # Objective (Eq. 12)
        self.lambda_lpips = float(cfg['lambda_lpips'])
        self.lambda_dino = float(cfg['lambda_dino'])
        self.pdv_weight = float(cfg['pdv_weight'])
        self.pdv_scale = float(cfg['pdv_scale'])
        self._dino_model = None

        # Optimization
        self.lr = float(cfg['lr'])
        self.sparse_steps = int(cfg['sparse_steps'])
        self.dense_steps = int(cfg['dense_steps'])
        self.lr_patience = int(cfg['lr_patience'])
        self.lr_decay_factor = float(cfg['lr_decay_factor'])
        self.lr_max_decays = int(cfg['lr_max_decays'])

        # Batching
        self.diffusion_batch_size = int(cfg['diffusion_batch_size'])
        self.decode_batch_size = int(cfg['decode_batch_size'])
        self.lpips_pair_batch_size = int(cfg['lpips_pair_batch_size'])
        self.dino_pair_batch_size = int(cfg['dino_pair_batch_size'])

        self.embed_uncond = pipe.prompt2embed('')

    # ------------------------------------------------------------------
    # Text conditioning and endpoint inversion
    # ------------------------------------------------------------------

    def _setup_embeddings(self):
        imgA = Image.open(self.pathA)
        imgB = Image.open(self.pathB)
        latA0 = self.pipe.img2latent(imgA)
        latB0 = self.pipe.img2latent(imgB)
        self.embed_condA = self.text_inv.text_inversion(self.promptA, latA0)
        self.embed_condB = self.text_inv.text_inversion(self.promptB, latB0)
        gc.collect()
        torch.cuda.empty_cache()

    def _get_cond(self, t: float) -> torch.Tensor:
        return (1.0 - t) * self.embed_condA + t * self.embed_condB

    def _prepare_endpoints(self):
        imgA = Image.open(self.pathA)
        imgB = Image.open(self.pathB)
        # The saved endpoint frames are the input images.
        self._origA_pil = imgA.convert("RGB").resize((512, 512), Image.LANCZOS)
        self._origB_pil = imgB.convert("RGB").resize((512, 512), Image.LANCZOS)
        latA0 = self.pipe.img2latent(imgA)
        latB0 = self.pipe.img2latent(imgB)
        self._latA_noise = self._invert(latA0, 0.0)
        self._latB_noise = self._invert(latB0, 1.0)

    def _invert(self, lat0: torch.Tensor, t_param: float) -> torch.Tensor:
        prompt_cfg = torch.cat([self.embed_uncond, self._get_cond(t_param)])
        return self.pipe.latent_forward_inversion(lat0, prompt_cfg, noise_level=1.0, guidance_scale=GUIDANCE_SCALE)

    # ------------------------------------------------------------------
    # Initial path and densification
    # ------------------------------------------------------------------

    def _build_slerp_init_path(self) -> torch.Tensor:
        """SLERP between the endpoint noises (both rescaled to their mean norm). Returns (17, 4, 64, 64)."""
        pA = self._latA_noise.reshape(-1)
        pB = self._latB_noise.reshape(-1)
        radius = 0.5 * (torch.norm(pA) + torch.norm(pB))
        pA = norm_fix(pA, radius)
        pB = norm_fix(pB, radius)
        z_init_list = []
        for t in np.linspace(0.0, 1.0, NUM_FRAMES):
            pt = slerp(pA, pB, float(t))
            pt = norm_fix(pt, radius)
            z_init_list.append(pt.reshape(1, 4, 64, 64))
        z_init = torch.cat(z_init_list, dim=0)
        return z_init.detach().to(self.device)

    @staticmethod
    def _slerp_init_within_segments(z_global: torch.Tensor, frames: list, segments: list) -> None:
        """Initialize `frames` in place by SLERP between the endpoints of their segment."""
        frame_to_segment = {}
        for (left, right) in segments:
            for idx in range(left + 1, right):
                if idx in frames:
                    frame_to_segment[idx] = (left, right)
        with torch.no_grad():
            for idx in frames:
                left, right = frame_to_segment[idx]
                local_t = float(idx - left) / float(right - left)
                pA = z_global[left].reshape(-1)
                pB = z_global[right].reshape(-1)
                pt = slerp(pA, pB, local_t)
                radius = 0.5 * (pA.norm() + pB.norm())
                pt = norm_fix(pt, radius)
                z_global[idx] = pt.reshape(1, 4, 64, 64)

    # ------------------------------------------------------------------
    # One optimization stage
    # ------------------------------------------------------------------

    def _run_stage(self, z_global: torch.Tensor, optimize_indices: list, support_indices: list,
                   num_steps: int, name: str) -> None:
        """Optimize the noise latents of `optimize_indices` in place, with the loss on consecutive
        pairs of `support_indices`."""
        N = NUM_FRAMES
        n_opt = len(optimize_indices)
        n_pairs = len(support_indices) - 1

        # Frames in the loss that are not optimized in this stage are denoised and decoded once.
        optimize_set = set(optimize_indices)
        frozen_support = [fi for fi in support_indices if fi not in optimize_set]

        print(f"\n-- {name} stage: optimizing frames {optimize_indices} for {num_steps} steps")

        # The optimization variables are residuals added to the stage's initial latents.
        with torch.no_grad():
            z_init_opt = []
            for idx in optimize_indices:
                z_init_opt.append(z_global[idx].clone())
        residuals = []
        for _ in range(n_opt):
            r = torch.zeros(1, 4, 64, 64, dtype=torch.float32, device=self.device, requires_grad=True)
            residuals.append(r)

        loss_fn = lpips.LPIPS(net='alex').to(self.device)
        _freeze_module(loss_fn)
        self._load_dino_model_if_needed()
        _freeze_module(self.pipe.vae)

        def make_optimizer(params, lr):
            # Adam on the surrogate direction q(Z) (Eq. 6).
            return torch.optim.Adam(params, lr=lr)
        optimizer = make_optimizer(residuals, self.lr)

        # Learning-rate decay on plateau, with rollback to the best iterate.
        best_loss = float('inf')
        no_improve = 0
        n_decays = 0
        best_residuals = None
        best_step = 0

        # Denoise and decode the frozen support frames once.
        frozen_denoised_cache = {}
        frozen_decoded_cache = {}
        if frozen_support:
            with torch.no_grad():
                frozen_lats = [z_global[fidx:fidx + 1] for fidx in frozen_support]
                frozen_tparams = [float(fidx) / float(N - 1) for fidx in frozen_support]
                frozen_denoised_list = self._denoise_latents_batched(frozen_lats, frozen_tparams)
                for k, fidx in enumerate(frozen_support):
                    frozen_denoised_cache[fidx] = frozen_denoised_list[k].detach()
            decode_bs = self.decode_batch_size
            with torch.no_grad():
                frozen_list = list(frozen_support)
                for ci in range(0, len(frozen_list), decode_bs):
                    chunk_idxs = frozen_list[ci: ci + decode_bs]
                    chunk_lats = torch.cat([frozen_denoised_cache[fidx] for fidx in chunk_idxs], dim=0)
                    lat_vae = chunk_lats / self.pipe.vae.config.scaling_factor
                    chunk_imgs = self.pipe.vae.decode(lat_vae)['sample']
                    for j, fidx in enumerate(chunk_idxs):
                        frozen_decoded_cache[fidx] = chunk_imgs[j:j + 1].detach()

        # PDV gradient per pair: (pdv_weight / pdv_scale) * 2 (d_i - mu) / |P|. Since pairs are processed in chunks,
        # mu is the mean LPIPS distance of the previous step (seeded here at the initial path).
        with torch.no_grad():
            z_path_tmp = z_global.clone()
            for k, idx in enumerate(optimize_indices):
                z_path_tmp[idx] = z_init_opt[k] + residuals[k].data
            init_dists = []
            support_denoised = {}
            dyn_fidxs = [fidx for fidx in support_indices if fidx not in frozen_denoised_cache]
            for fidx in support_indices:
                if fidx in frozen_denoised_cache:
                    support_denoised[fidx] = frozen_denoised_cache[fidx]
            if dyn_fidxs:
                dyn_lats = [z_path_tmp[fidx:fidx + 1] for fidx in dyn_fidxs]
                dyn_tps = [float(fidx) / float(N - 1) for fidx in dyn_fidxs]
                dyn_den = self._denoise_latents_batched(dyn_lats, dyn_tps)
                for k, fidx in enumerate(dyn_fidxs):
                    support_denoised[fidx] = dyn_den[k].detach()
            for pi in range(n_pairs):
                fi_a = support_indices[pi]
                fi_b = support_indices[pi + 1]
                img_a = self._vae_decode_to_tensor(support_denoised[fi_a])
                img_b = self._vae_decode_to_tensor(support_denoised[fi_b])
                d = loss_fn(img_a, img_b).reshape([]).item()
                init_dists.append(d)
            mu_prev = float(np.mean(init_dists))
            del support_denoised, z_path_tmp
        gc.collect()
        torch.cuda.empty_cache()

        for step_idx in tqdm(range(num_steps), desc=f'  {name}'):
            step_1 = step_idx + 1

            # 1. Current path.
            with torch.no_grad():
                z_path = z_global.clone()
                for k, idx in enumerate(optimize_indices):
                    z_path[idx] = z_init_opt[k] + residuals[k].data

            # Residuals before this step (the iterate that produces this step's loss), for the rollback.
            pre_step_residuals = [r.data.clone() for r in residuals]

            # 2. Denoise the optimized frames without gradients (black-box diffusion map).
            with torch.no_grad():
                support_denoised = {}
                for fidx in support_indices:
                    if fidx in frozen_denoised_cache:
                        support_denoised[fidx] = frozen_denoised_cache[fidx]
                dyn_sup = [fidx for fidx in support_indices if fidx not in frozen_denoised_cache]
                if dyn_sup:
                    dyn_lats = [z_path[fidx:fidx + 1] for fidx in dyn_sup]
                    dyn_tps = [float(fidx) / float(N - 1) for fidx in dyn_sup]
                    dyn_den = self._denoise_latents_batched(dyn_lats, dyn_tps)
                    for k, fidx in enumerate(dyn_sup):
                        support_denoised[fidx] = dyn_den[k].detach()

            # 3. Clean latents of the optimized frames become leaves: the gradient of the loss w.r.t. them
            #    is the surrogate update direction for the noise latents.
            x0_leaves = {}
            for fidx in support_indices:
                if fidx in optimize_set:
                    leaf = support_denoised[fidx].clone().requires_grad_(True)
                    x0_leaves[fidx] = leaf

            # 4. Loss on consecutive pairs, processed in chunks (decode with gradients, loss, backward);
            #    gradients accumulate on the leaves.
            scale = 1.0 / n_pairs
            pdv_coeff = float(self.pdv_weight / self.pdv_scale)
            decode_bs = self.decode_batch_size
            lpips_bs = self.lpips_pair_batch_size
            dino_bs = self.dino_pair_batch_size

            # 4a. LPIPS path length + PDV.
            lpips_sum = 0.0
            lpips_scalars = []
            for ci in range(0, n_pairs, lpips_bs):
                ce = min(ci + lpips_bs, n_pairs)
                B_chunk = ce - ci
                chunk_decoded = self._decode_chunk(support_indices, ci, ce, frozen_decoded_cache, x0_leaves, decode_bs)
                imgs_a = torch.cat([chunk_decoded[support_indices[pi]] for pi in range(ci, ce)], dim=0)
                imgs_b = torch.cat([chunk_decoded[support_indices[pi + 1]] for pi in range(ci, ce)], dim=0)
                dists = loss_fn(imgs_a, imgs_b).reshape(-1)

                chunk_scalars = []
                for j in range(B_chunk):
                    d_val = float(dists[j].item())
                    lpips_scalars.append(d_val)
                    lpips_sum += d_val
                    chunk_scalars.append(d_val)

                chunk_loss = torch.zeros((), device=self.device)
                for j in range(B_chunk):
                    pair_l = torch.zeros((), device=self.device)
                    pair_l = pair_l + self.lambda_lpips * dists[j]
                    w_i = 2.0 * (chunk_scalars[j] - mu_prev)
                    pair_l = pair_l + pdv_coeff * w_i * dists[j]
                    chunk_loss = chunk_loss + pair_l * scale
                chunk_loss.backward()
                del chunk_decoded, imgs_a, imgs_b, dists, chunk_loss

            # 4b. DINO path length.
            dino_sum = 0.0
            for ci in range(0, n_pairs, dino_bs):
                ce = min(ci + dino_bs, n_pairs)
                B_chunk = ce - ci
                chunk_decoded = self._decode_chunk(support_indices, ci, ce, frozen_decoded_cache, x0_leaves, decode_bs)
                imgs_a = torch.cat([chunk_decoded[support_indices[pi]] for pi in range(ci, ce)], dim=0)
                imgs_b = torch.cat([chunk_decoded[support_indices[pi + 1]] for pi in range(ci, ce)], dim=0)
                imgs_ab = torch.cat([imgs_a, imgs_b], dim=0)
                tokens = self._dino_patch_tokens(imgs_ab)
                tok_a = tokens[:B_chunk]
                tok_b = tokens[B_chunk:]
                fa = torch.nn.functional.normalize(tok_a, p=2, dim=-1)
                fb = torch.nn.functional.normalize(tok_b, p=2, dim=-1)
                sim = (fa * fb).sum(dim=-1)
                pair_dists = (1.0 - sim).mean(dim=1)

                for j in range(B_chunk):
                    dino_sum += float(pair_dists[j].item())

                chunk_loss = torch.zeros((), device=self.device)
                for j in range(B_chunk):
                    chunk_loss = chunk_loss + (self.lambda_dino * pair_dists[j] * scale)
                chunk_loss.backward()
                del chunk_decoded, imgs_a, imgs_b, imgs_ab, tokens, chunk_loss

            # 5. PDV value and mean for the next step.
            d_arr = np.array(lpips_scalars, dtype=np.float64)
            mu_now = float(d_arr.mean())
            pdv_var = float(((d_arr - mu_now) ** 2).mean())
            pdv_val_scalar = float(self.pdv_weight * pdv_var / self.pdv_scale)
            mu_prev = mu_now

            # 6. Surrogate gradient: copy the gradients of the clean latents to the noise residuals.
            optimizer.zero_grad()
            for k, idx in enumerate(optimize_indices):
                leaf = x0_leaves.get(idx)
                if leaf is not None and leaf.grad is not None:
                    residuals[k].grad = leaf.grad.clone()
                else:
                    residuals[k].grad = torch.zeros_like(residuals[k])

            # 7. Gradient step.
            optimizer.step()

            # 8. Learning-rate decay on plateau (the loss is the one of the pre-step iterate).
            lpips_mean = lpips_sum / n_pairs
            dino_mean = dino_sum / n_pairs
            smooth_mean = self.lambda_lpips * lpips_mean + self.lambda_dino * dino_mean
            plateau_loss = smooth_mean + pdv_val_scalar
            if self.lr_patience <= 0:
                pass  # decay on plateau disabled
            elif plateau_loss < best_loss:
                best_loss = plateau_loss
                no_improve = 0
                best_step = step_1
                best_residuals = pre_step_residuals
            else:
                no_improve += 1
                if no_improve >= self.lr_patience:
                    if self.lr_max_decays > 0 and n_decays >= self.lr_max_decays:
                        pass  # decay budget used up: keep the current learning rate
                    else:
                        old_lr = optimizer.param_groups[0]['lr']
                        new_lr = old_lr * self.lr_decay_factor
                        # Roll back to the best iterate and restart the optimizer with the lower rate.
                        if best_residuals is not None:
                            with torch.no_grad():
                                for k in range(n_opt):
                                    residuals[k].data.copy_(best_residuals[k])
                        optimizer = make_optimizer(residuals, new_lr)
                        n_decays += 1
                        print(f"    step {step_1}: no improvement for {self.lr_patience} steps -> rolled back to "
                              f"step {best_step}, lr {old_lr:.2e} -> {new_lr:.2e}")
                    no_improve = 0

            if step_1 % 5 == 0 or step_1 == 1:
                print(f"    step {step_1:>4d}  LPIPS={lpips_mean:.6f}  DINO={dino_mean:.6f}  "
                      f"PDV={pdv_val_scalar:.6f}  total={plateau_loss:.6f}")

            del x0_leaves, support_denoised
            if step_1 % 10 == 0:
                torch.cuda.empty_cache()

        # Commit the last iterate.
        with torch.no_grad():
            for k, idx in enumerate(optimize_indices):
                z_global[idx] = z_init_opt[k] + residuals[k].data

        del residuals, optimizer, frozen_denoised_cache, frozen_decoded_cache
        gc.collect()
        torch.cuda.empty_cache()

    def _decode_chunk(self, support_indices, ci, ce, frozen_decoded_cache, x0_leaves, decode_bs) -> dict:
        """Images of the frames of pairs ci..ce-1: frozen frames from the cache, optimized frames decoded
        (in batches of decode_bs) with gradients."""
        needed_fidxs = []
        seen = set()
        for pi in range(ci, ce + 1):
            fidx = support_indices[pi]
            if fidx not in seen:
                needed_fidxs.append(fidx)
                seen.add(fidx)
        chunk_decoded = {}
        dyn_to_decode = [f for f in needed_fidxs if f not in frozen_decoded_cache]
        for f in needed_fidxs:
            if f in frozen_decoded_cache:
                chunk_decoded[f] = frozen_decoded_cache[f]
        if dyn_to_decode:
            for di in range(0, len(dyn_to_decode), decode_bs):
                de = min(di + decode_bs, len(dyn_to_decode))
                d_idxs = dyn_to_decode[di:de]
                d_lats = torch.cat([x0_leaves[f] for f in d_idxs], dim=0)
                lat_vae = d_lats / self.pipe.vae.config.scaling_factor
                d_imgs = self.pipe.vae.decode(lat_vae)['sample']
                for j, f in enumerate(d_idxs):
                    chunk_decoded[f] = d_imgs[j:j + 1]
        return chunk_decoded

    # ------------------------------------------------------------------
    # Denoising, decoding and DINO helpers
    # ------------------------------------------------------------------

    def _denoise_latents_batched(self, lats: list, t_params: list) -> list:
        """50-step DDIM from pure noise, `diffusion_batch_size` frames per UNet call.
        Frame i is conditioned on the text embedding at t_params[i]. Call under torch.no_grad()."""
        n = len(lats)
        bs = self.diffusion_batch_size

        conds = []
        for tp in t_params:
            ec = self._get_cond(tp)
            conds.append(torch.cat([self.embed_uncond, ec], dim=0))

        denoise_steps = self.pipe.get_t(1.0)
        extra_step_kwargs = self.pipe.prepare_extra_step_kwargs(self.pipe.generator, eta=ETA)

        working = [lat.clone() for lat in lats]

        for t in denoise_steps:
            for start in range(0, n, bs):
                end = min(start + bs, n)
                chunk_size = end - start

                lat_batch = torch.cat(working[start:end], dim=0)

                # Classifier-free guidance formula: [uncond for all frames, cond for all frames].
                lat_input = torch.cat([lat_batch, lat_batch], dim=0)
                uncond_list = [conds[i][0:1] for i in range(start, end)]
                cond_list = [conds[i][1:2] for i in range(start, end)]
                prompt_batch = torch.cat(uncond_list + cond_list, dim=0)

                noise_pred_all = self.pipe.unet(lat_input, t, encoder_hidden_states=prompt_batch).sample

                noise_pred_uncond = noise_pred_all[:chunk_size]
                noise_pred_cond = noise_pred_all[chunk_size:]
                noise_pred = noise_pred_uncond + GUIDANCE_SCALE * (noise_pred_cond - noise_pred_uncond)

                for j in range(chunk_size):
                    step_out = self.pipe.scheduler.step(noise_pred[j:j + 1], t, lat_batch[j:j + 1],
                                                        **extra_step_kwargs)
                    working[start + j] = step_out.prev_sample

        return working

    def _vae_decode_to_tensor(self, lat: torch.Tensor) -> torch.Tensor:
        lat_vae = lat / self.pipe.vae.config.scaling_factor
        return self.pipe.vae.decode(lat_vae)['sample']

    def _load_dino_model_if_needed(self):
        if self._dino_model is not None:
            return
        model = AutoModel.from_pretrained(DINO_MODEL, revision=DINO_REVISION, output_hidden_states=False)
        model = model.to(self.device)
        _freeze_module(model)
        self._dino_model = model

    def _prep_for_dino(self, img: torch.Tensor) -> torch.Tensor:
        x = img.to(torch.float32)
        x = torch.clamp((x + 1.0) * 0.5, 0.0, 1.0)
        s = DINO_INPUT_SIZE
        if x.shape[-1] != s or x.shape[-2] != s:
            x = torch.nn.functional.interpolate(x, size=(s, s), mode='bilinear', align_corners=False)
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=x.device).view(1, 3, 1, 1)
        return (x - mean) / std

    def _dino_patch_tokens(self, img: torch.Tensor) -> torch.Tensor:
        """DINOv2 patch tokens (CLS token excluded)."""
        x = self._prep_for_dino(img)
        out = self._dino_model(pixel_values=x)
        return out.last_hidden_state[:, 1:, :]

    def _decode_path_to_pil(self, denoised_latents: list) -> list:
        """Decode the frames; the endpoint frames are the input images."""
        images = []
        with torch.no_grad():
            for lat in denoised_latents:
                images.append(self.pipe.latent2img(lat))
        images[0] = self._origA_pil
        images[-1] = self._origB_pil
        return images

    # ------------------------------------------------------------------
    # Full morph
    # ------------------------------------------------------------------

    def run(self, path_a: str, path_b: str, prompt_a: str, prompt_b: str, out_dir: str) -> list:
        """Morph image A into image B; saves frame_000..016.png and strip.png to out_dir."""
        self.pathA, self.pathB = path_a, path_b
        self.promptA, self.promptB = prompt_a, prompt_b
        os.makedirs(out_dir, exist_ok=True)

        self._setup_embeddings()
        self._prepare_endpoints()

        z_global = self._build_slerp_init_path()
        self._run_stage(z_global, SPARSE_OPTIMIZE, SPARSE_SUPPORT, self.sparse_steps, 'Sparse')
        self._slerp_init_within_segments(z_global, DENSIFY_FRAMES, DENSIFY_SEGMENTS)
        self._run_stage(z_global, DENSE_OPTIMIZE, DENSE_SUPPORT, self.dense_steps, 'Dense')

        # Final generation of all frames.
        with torch.no_grad():
            lats = [z_global[i:i + 1] for i in range(NUM_FRAMES)]
            t_params = [float(i) / float(NUM_FRAMES - 1) for i in range(NUM_FRAMES)]
            denoised = [d.detach() for d in self._denoise_latents_batched(lats, t_params)]
        images = self._decode_path_to_pil(denoised)

        for i, img in enumerate(images):
            img.save(os.path.join(out_dir, f'frame_{i:03d}.png'))
        make_strip(images).save(os.path.join(out_dir, 'strip.png'))
        print(f"\nSaved {len(images)} frames to {out_dir}")
        return images
