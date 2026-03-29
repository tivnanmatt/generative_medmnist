import os
import sys
import torch
import numpy as np
import pickle
import copy
import tqdm
import torch.nn as nn
from torch.utils.data import DataLoader
import wandb
import PIL.Image

# Setup EDM path - assuming it's in the same directory as this file or workspace relative
# For now, we'll try to use the existing path logic if possible
edm_path = os.path.join(os.path.dirname(__file__), 'edm')
if edm_path not in sys.path:
    sys.path.append(edm_path)

import dnnlib
from torch_utils import misc
from training.loss import EDMLoss

from stochastic_differential_equation import LinearSDE
from samplers import UnconditionalDiffusionSampler


class DiffusionModel(nn.Module):
    """
    Base class for diffusion models.
    Provides a standardized interface for sampling, training, and denoising.
    """
    def __init__(self, sde):
        super().__init__()
        assert isinstance(sde, LinearSDE), "sde must be an instance of LinearSDE"
        self.sde = sde

    def predict_x0(self, x_t, t):
        """
        Estimate the clean image x0 from noisy image x_t at time t.
        """
        raise NotImplementedError

    def predict_score_x_t(self, x_t, t, var_t_min=1e-8):
        """
        Estimate the score function (grad log p(x_t)) at time t.
        Uses Tweedie's formula: E[x_0 | x_t] = (x_t + var_t * score) / h_t
        => score = (h_t * E[x_0 | x_t] - x_t) / var_t
        """
        x0_est = self.predict_x0(x_t, t)
        h_t = self.sde.h(t)
        var_t = self.sde.var(t)
        var_t = torch.clamp(var_t, min=var_t_min)  # Avoid division by zero

        if isinstance(h_t, torch.Tensor):
            h_t = h_t.view(-1, 1, 1, 1)
        if isinstance(var_t, torch.Tensor):
            var_t = var_t.view(-1, 1, 1, 1)
            

        score = (h_t * x0_est - x_t) / var_t
        return score
    
    def predict_flow_velocity_x_t(self, x_t, t, v_t_min=1e-8):
        """
        Estimate the flow velocity f(x_t, t) at time t.
        For linear SDEs, f(x_t, t) = (h_t * E[x_0 | x_t] - x_t) / t
        """
        score_t = self.predict_score_x_t(x_t, t, v_t_min)
        f_t = self.sde.f_coeff(t) 
        g_t = self.sde.g(t)
        v_t = f_t + 0.5 * (g_t ** 2) * score_t
        return v_t
    
    def load_model(self, path):
        """
        Load model weights from the specified path.
        """
        raise NotImplementedError

    def train_step(self, images, labels=None, optimizer=None):
        """
        Perform a single training step.
        """
        raise NotImplementedError

    def val_step(self, images, labels=None):
        """
        Perform a single validation step.
        """
        raise NotImplementedError

    def train(self, train_loader, val_loader, num_epochs, optimizer, device):
        """
        Run a full training loop using standard DataLoaders.
        """
        raise NotImplementedError

    def validate(self, val_loader, device):
        """
        Run a full validation pass.
        """
        raise NotImplementedError

    def sample(self, x_T, t_steps, labels=None, method='heun', langevin_rate=0.0):
        """
        Sample from the model using the provided schedule (t_steps).
        """
        sampler = UnconditionalDiffusionSampler(self, method=method, langevin_rate=langevin_rate)
        return sampler.sample(x_T, t_steps, labels=labels)

from stochastic_differential_equation import EDMSDE

class ElucidatingDiffusionModel(DiffusionModel):
    """
    Wrapper for NVIDIA's EDM (Elucidating Diffusion Models) framework.
    Simplifies the complex preconditioning and sampling logic into a standard interface.
    """
    def __init__(self, sde, device=torch.device('cuda:0'), ema_beta=0.999, sigma_min=0.002, sigma_max=80, rho=7):
        super().__init__(sde=sde)
        self.device = device
        self.net = None
        self.loss_fn = None
        self.ema = None
        self.ema_beta = ema_beta
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.rho = rho

    def predict_x0(self, x_t, t, labels=None, no_grad=False):
        """
        In EDM, the network inherently returns the denoised estimate (D_x).
        t corresponds to the noise level (sigma).
        """
        if self.net is None:
            raise ValueError("Model not loaded or initialized.")
        
        # In EDM, 't' is passed as 'sigma'
        # Labels are handled as conditioned inputs (zeros for unconditional)
        if labels is None:
            labels = torch.zeros([x_t.shape[0], self.net.label_dim], device=self.device)
            
        if no_grad:
            with torch.no_grad():
                denoised = self.net(x_t.to(self.device), t.to(self.device), labels.to(self.device))
        else:
            denoised = self.net(x_t.to(self.device), t.to(self.device), labels.to(self.device))
        return denoised

    def load_model(self, path):
        """
        Load an EDM .pkl snapshot.
        """
        print(f'Loading EDM model from "{path}"...')
        with dnnlib.util.open_url(path) as f:
            data = pickle.load(f)
        
        # Extract EMA model if present, else use 'net'
        if 'ema' in data:
            self.net = data['ema'].to(self.device)
        else:
            self.net = data['net'].to(self.device)
        
        # Ensure gradients are enabled for training
        self.net.train().requires_grad_(True)
        
        # Initialize EMA as a copy
        self.ema = copy.deepcopy(self.net).eval().requires_grad_(False)
        return self.net

    def init_model(self, class_name='training.networks.EDMPrecond', model_channels=192, **kwargs):
        """
        Initialize a new EDM model.
        """
        interface_kwargs = dict(
            img_resolution=kwargs.pop('img_resolution', 64),
            img_channels=kwargs.pop('img_channels', 3),
            label_dim=kwargs.pop('label_dim', 1000)
        )
        self.net = dnnlib.util.construct_class_by_name(
            class_name=class_name, 
            model_channels=model_channels,
            **interface_kwargs, 
            **kwargs
        ).to(self.device)
        self.ema = copy.deepcopy(self.net).eval().requires_grad_(False).to(self.device)
        return self.net

    def train_step(self, images, labels=None, optimizer=None, batch_size=16):
        """
        EDM-style training step using the provided loss function.
        """
        if self.loss_fn is None:
            self.loss_fn = EDMLoss()

        if labels is None:
            # Match the shape logic from the old script (usually 1000 for ImageNet pretraining)
            label_dim = getattr(self.net, 'label_dim', 0)
            labels = torch.zeros([images.shape[0], label_dim], device=self.device)

        optimizer.zero_grad(set_to_none=True)
        # Normalize images to [-1, 1] if they are uint8
        if images.dtype == torch.uint8:
            images = (images.to(self.device).to(torch.float32) / 127.5 - 1)
        else:
            images = images.to(self.device)
            
        loss = self.loss_fn(net=self.net, images=images, labels=labels.to(self.device))
        loss.sum().backward()
        
        optimizer.step()

        # Update EMA: Match old script's adaptive schedule
        ema_beta = 0.5 ** (batch_size / 500000.0)
        for p_ema, p_net in zip(self.ema.parameters(), self.net.parameters()):
            p_ema.copy_(p_net.detach().lerp(p_ema, ema_beta))
            
        return loss.mean().item()

    def val_step(self, images, labels=None):
        """
        Perform a single validation step.
        """
        if self.loss_fn is None:
            self.loss_fn = EDMLoss()

        if labels is None:
            label_dim = getattr(self.net, 'label_dim', 0)
            labels = torch.zeros([images.shape[0], label_dim], device=self.device)

        if images.dtype == torch.uint8:
            images = (images.to(self.device).to(torch.float32) / 127.5 - 1)
        else:
            images = images.to(self.device)

        with torch.no_grad():
            loss = self.loss_fn(net=self.net, images=images, labels=labels.to(self.device))
        return loss.mean().item()

    def train(self, train_loader, val_loader, num_epochs, optimizer, run_dir=None, use_wandb=False):
        """
        High-level training loop.
        """
        self.net.to(self.device).train()
        self.ema.to(self.device).eval()
        
        if use_wandb:
            if not wandb.run:
                run_name = os.path.basename(run_dir) if (run_dir and os.path.basename(run_dir)) else "edm-train"
                wandb.init(project="medmnist-finetune", name=run_name)
            
            # Log hyperparameters
            wandb.config.update({
                "num_epochs": num_epochs,
                "ema_beta": self.ema_beta,
                "sigma_min": self.sigma_min,
                "sigma_max": self.sigma_max,
                "rho": self.rho
            })

        for epoch in range(num_epochs):
            print(f"Epoch {epoch} Starting...")
            self.net.train()
            epoch_losses = []
            pbar = tqdm.tqdm(total=len(train_loader), unit='batch', desc=f'Epoch {epoch}')
            
            for images, labels in train_loader:
                loss_val = self.train_step(images, labels, optimizer, batch_size=images.shape[0])
                epoch_losses.append(loss_val)
                pbar.update(1)
                pbar.set_postfix(loss=f"{loss_val:.4f}")
                if use_wandb:
                    wandb.log({"train_loss": loss_val})
            
            pbar.close()
            avg_train_loss = sum(epoch_losses) / len(epoch_losses)
            print(f"Epoch {epoch} Avg Train Loss: {avg_train_loss:.4f}")

            # Validation
            self.net.eval()
            val_losses = []
            for vimg, vlbl in val_loader:
                vloss = self.val_step(vimg, vlbl)
                val_losses.append(vloss)
            
            avg_val_loss = sum(val_losses) / len(val_losses)
            print(f"Epoch {epoch} Val Loss: {avg_val_loss:.4f}")
            if use_wandb:
                wandb.log({"val_loss": avg_val_loss, "epoch": epoch})

            # Save Snapshot
            if run_dir:
                os.makedirs(run_dir, exist_ok=True)
                snapshot_path = os.path.join(run_dir, f'network-snapshot-epoch-{epoch:03d}.pkl')
                with open(snapshot_path, 'wb') as f:
                    pickle.dump({'ema': self.ema.cpu(), 'net': self.net.cpu()}, f)
                self.ema.to(self.device)
                self.net.to(self.device)
                print(f'Snapshot saved to {snapshot_path}')

                # Generate samples
                self.generate_and_log_samples(run_dir, epoch, use_wandb)

    def generate_and_log_samples(self, run_dir, epoch=None, use_wandb=False, num_samples=8, batch_size=4):
        print(f'Generating {num_samples} samples...')
        sample_dir = os.path.join(run_dir, 'samples')
        os.makedirs(sample_dir, exist_ok=True)
        
        self.ema.eval().to(self.device)
        
        # In EDM, samplers can be memory heavy, so we sample in smaller batches
        sampler = UnconditionalDiffusionSampler(self, method='heun')
        
        # Time step discretization logic
        num_steps = 18
        step_indices = torch.arange(num_steps, dtype=torch.float64, device=self.device)
        t_steps = (self.sigma_max ** (1 / self.rho) + step_indices / (num_steps - 1) * (self.sigma_min ** (1 / self.rho) - self.sigma_max ** (1 / self.rho))) ** self.rho
        t_steps = torch.cat([self.net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])

        all_images = []
        for i in range(0, num_samples, batch_size):
            cur_batch_size = min(batch_size, num_samples - i)
            shape = [cur_batch_size, self.net.img_channels, self.net.img_resolution, self.net.img_resolution]
            with torch.no_grad():
                x_T = torch.randn(shape, device=self.device)
                images = sampler.sample(x_T, t_steps)
            all_images.append(images.cpu())
            torch.cuda.empty_cache()
        
        images = torch.cat(all_images, dim=0)
        
        # Denormalize
        images = (images * 127.5 + 128).clip(0, 255).to(torch.uint8).numpy()
        
        wandb_images = []
        for i in range(num_samples):
            img_np = images[i]
            if img_np.shape[0] == 3:
                img_np = img_np.transpose(1, 2, 0) # CHW -> HWC
            else:
                img_np = img_np[0] # BW
            
            img = PIL.Image.fromarray(img_np)
            suffix = f'_epoch_{epoch:03d}' if epoch is not None else ''
            filename = f'sample_{i:02d}{suffix}.png'
            img.save(os.path.join(sample_dir, filename))
            if use_wandb:
                wandb_images.append(wandb.Image(img, caption=f"Sample {i} (Epoch {epoch})"))
        
        if use_wandb and epoch is not None:
            wandb.log({"samples": wandb_images, "epoch": epoch})

    def validate(self, val_loader, device=None):
        if device: self.device = device
        self.net.eval()
        total_loss = 0
        with torch.no_grad():
            for images, labels in val_loader:
                if images.max() > 1.0: images = images / 127.5 - 1.0
                loss = self.loss_fn(net=self.net, images=images.to(self.device), labels=labels.to(self.device) if labels is not None else None)
                total_loss += loss.mean().item()
        return total_loss / len(val_loader)
