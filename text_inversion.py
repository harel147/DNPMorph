"""Textual inversion of an endpoint image: optimizes its CLIP text embedding (paper App. C.2)."""

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from tqdm import tqdm


class TextInversion:
    def __init__(self, pipe, ti_lr, ti_steps, ti_batch_size=2):
        self.pipe = pipe
        self.ti_lr = ti_lr
        self.ti_steps = ti_steps
        self.ti_batch_size = ti_batch_size

    def text_inversion(self, prompt, latent):
        """Optimize the CLIP embedding of `prompt` with the noise-prediction loss on noised copies of `latent`."""
        print('Textual inversion...')
        embed_cond = self.pipe.prompt2embed(prompt)
        latent = latent.detach()
        embed_cond_opt = embed_cond.clone().requires_grad_(True)
        optimizer = torch.optim.AdamW([embed_cond_opt], lr=self.ti_lr)
        # Note: prepare_model wraps pipe.unet.forward in fp16 autocast for the rest of the process, so all later
        # UNet calls (inversion, optimization, final generation) run under it, as in the runs reported in the paper.
        accelerator = Accelerator(gradient_accumulation_steps=1, mixed_precision='fp16')
        unet = accelerator.prepare_model(self.pipe.unet)
        optimizer = accelerator.prepare_optimizer(optimizer)
        if latent.shape[0] < self.ti_batch_size:
            latent = latent.repeat(self.ti_batch_size, 1, 1, 1)
        for _ in tqdm(range(self.ti_steps)):
            optimizer.zero_grad()
            indices = torch.randperm(latent.shape[0])[:self.ti_batch_size]
            lat = latent[indices]
            noise = torch.randn_like(lat)
            t = torch.randint(self.pipe.scheduler.config.num_train_timesteps, (self.ti_batch_size,),
                              device=self.pipe.device)
            lat_t = self.pipe.scheduler.add_noise(lat, noise, t)
            model_pred = unet(lat_t, t, encoder_hidden_states=embed_cond_opt.repeat(self.ti_batch_size, 1, 1)).sample
            loss = F.mse_loss(model_pred.float(), noise.float(), reduction='mean')
            accelerator.backward(loss)
            optimizer.step()
        embed_cond_opt.requires_grad_(False)
        return embed_cond_opt
