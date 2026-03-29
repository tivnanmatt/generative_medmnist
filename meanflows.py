import torch
import torch.nn as nn
import numpy as np
from diffusion_models import ElucidatingDiffusionModel
from stochastic_differential_equation import OrdinaryDifferentialEquation, OptimalTransportSDE

class MeanFlowModel(nn.Module):
    """
    Base class for MeanFlow models.
    MeanFlows learn the average velocity field between states at time r and t (r < t).
    Function signature: (x_t, r, t) -> u(x_t, r, t)
    where u(x_t, r, t) = (x_t - x_r) / (t - r)
    """
    def __init__(self, sde=None):
        super().__init__()
        if sde is None:
            sde = OptimalTransportSDE()
        self.sde = sde

    def predict_mean_flow(self, x_t, r, t):
        """
        Estimate the average velocity u(x_t, r, t) from noisy state x_t at time t.
        u(x_t, r, t) = (t - r)^{-1} \int_r^t v_\tau d\tau = (x_t - x_r) / (t - r)
        """
        raise NotImplementedError

    def predict_flow_velocity(self, x_t, t):
        """
        Instantaneous velocity field v(x, t) = lim_{r->t} u(x, r, t)
        """
        # Ensure t is a tensor for batch operations
        if isinstance(t, (float, int)):
            t_tensor = torch.full((x_t.shape[0],), float(t), device=x_t.device)
        else:
            t_tensor = t

        # Use the limit property: v(x, t) = u(x, r=t, t)
        return self.predict_mean_flow(x_t, t_tensor, t_tensor)

    def predict_score_x_t(self, x_t, t):
        """
        Estimate the score function from the flow velocity.
        For linear SDEs: v_t = f_t * x_t + 0.5 * g_t^2 * score_t
        Solving for score_t:
        score_t = 2 * (v_t - f_t * x_t) / g_t^2
        """
        v_field = self.predict_flow_velocity(x_t, t)
        f_t = self.sde.f_coeff(t).view(-1, 1, 1, 1)
        g_t = self.sde.g(t).view(-1, 1, 1, 1)
        
        g_t2_safe = torch.clamp(g_t**2, min=1e-8)
        score = 2 * (v_field - f_t * x_t) / g_t2_safe
        return score

    def predict_x0(self, x_t, t):
        """
        Estimate x0 from x_t using the average velocity u(x_t, r=0, t).
        u(x_t, r=0, t) = (x_t - x_0) / t  => x_0 = x_t - u * t
        """
        if isinstance(t, (float, int)):
            t_tensor = torch.full((x_t.shape[0],), float(t), device=x_t.device)
        else:
            t_tensor = t
            
        r_zero = torch.zeros_like(t_tensor)
        u_0_t = self.predict_mean_flow(x_t, r_zero, t_tensor)
        
        # Reshape t for broadcasting if necessary
        t_batch = t_tensor.view(-1, 1, 1, 1)
        return x_t - u_0_t * t_batch

    def forward(self, x_t, r, t):
        """Alias for predict_mean_flow(x_t, r, t)."""
        return self.predict_mean_flow(x_t, r, t)


class PixelMeanFlowModel(MeanFlowModel):
    """
    MeanFlow model that predicts x_0 by extrapolation and uses the derivation for Linear SDEs 
    to compute the average velocity.
    """
    def __init__(self, sde=None):
        super().__init__(sde=sde)

    def predict_x0_extrap(self, x_t, t):
        """Directly estimate the clean image x0 from noisy image x_t at time t."""
        raise NotImplementedError

    def predict_mean_flow(self, x_t, r, t):
        x0_hat = self.predict_x0_extrap(x_t, t)
        
        # Ensure t and r are tensors for consistency
        if isinstance(t, (float, int)):
            t = torch.full((x_t.shape[0],), float(t), device=x_t.device)
        if isinstance(r, (float, int)):
            r = torch.full((x_t.shape[0],), float(r), device=x_t.device)
            
        h_r = self.sde.h(r).view(-1, 1, 1, 1)
        h_t = self.sde.h(t).view(-1, 1, 1, 1)
        var_r = self.sde.var(r).view(-1, 1, 1, 1)
        var_t = self.sde.var(t).view(-1, 1, 1, 1)
        
        # Estimate x_r using Tweedie-like formula for Linear SDE
        # x_r_hat = E[x_r | x_t] = h_r * x0_hat + sqrt(var_r / var_t) * (x_t - h_t * x0_hat)
        ratio = torch.sqrt(var_r / (var_t + 1e-8))
        x_r_hat = h_r * x0_hat + ratio * (x_t - h_t * x0_hat)
        
        # u(x_t, r, t) = (x_t - x_r_hat) / (t - r)
        dt = (t - r).view(-1, 1, 1, 1)
        # Handle the r=t case for instantaneous velocity limit
        u = (x_t - x_r_hat) / (dt + 1e-8)
        return u


class EDMPixelMeanFlowModel(PixelMeanFlowModel):
    """
    PixelMeanFlow specialized for EDM models.
    """
    def __init__(self, edm_model):
        super().__init__(sde=edm_model.sde)
        self.edm = edm_model

    def predict_x0_extrap(self, x_t, t):
        # EDM's network returns x0 estimate directly. 
        # In EDM, 't' is sigma.
        x0_est = self.edm.predict_x0(x_t, t)
        h_t = self.sde.h(t).view(-1, 1, 1, 1)
        
        # Scale by h_t inverse to match the meanflow's expected input scale
        # (Though for EDM SDE h_t is always 1, this keeps it generic)
        h_t_safe = torch.where(h_t.abs() < 1e-4, torch.ones_like(h_t), h_t)
        return x0_est / h_t_safe

    def train_step(self, images, optimizer):
        """
        Perform one training step for pMF.
        In pMF, we sample t ~ P(t) and r ~ Uniform(0, t).
        """
        self.edm.net.train()
        optimizer.zero_grad()
        
        # Normalize images to [-1, 1] range to match standard normal noise scale
        img_min = images.min()
        img_max = images.max()
        if img_max > 1.0: # likely [0, 255]
            x_0 = (images.float() / 127.5) - 1.0
        else: # likely [0, 1]
            x_0 = (images.float() * 2.0) - 1.0
        x_0 = x_0.to(self.device).float()
        
        # Sample t from a distribution (e.g., log-normal as in EDM or uniform)
        # For pMF, often t is sampled from the full range [sigma_min, sigma_max]
        t = torch.exp(torch.randn((x_0.shape[0],), device=self.device) * 1.2 + (-1.2))
        t = torch.clamp(t, self.edm.sigma_min, self.edm.sigma_max)
        
        # Sample r uniformly between 0 and t
        r = torch.rand_like(t) * t
        
        # Reshape for broadcasting
        t_batch = t.view(-1, 1, 1, 1)
        r_batch = r.view(-1, 1, 1, 1)
        
        loss = self.compute_loss(x_0, r_batch, t_batch)
        loss.backward()
        optimizer.step()
        
        return loss.item()

    def train(self, train_loader, val_loader, num_epochs, optimizer, run_dir=None, use_wandb=False):
        """
        High-level training loop for pMF.
        """
        import tqdm
        import wandb
        import os
        import pickle

        self.edm.net.to(self.device).train()
        
        if use_wandb:
            if not wandb.run:
                run_name = os.path.basename(run_dir) if (run_dir and os.path.basename(run_dir)) else "pmf-train"
                wandb.init(project="medmnist-meanflow", name=run_name)

        for epoch in range(num_epochs):
            print(f"Epoch {epoch} Starting...")
            self.edm.net.train()
            epoch_losses = []
            pbar = tqdm.tqdm(total=len(train_loader), unit='batch', desc=f'Epoch {epoch}')
            
            for images, labels in train_loader:
                loss_val = self.train_step(images, optimizer)
                epoch_losses.append(loss_val)
                pbar.update(1)
                pbar.set_postfix(loss=f"{loss_val:.4f}")
                if use_wandb:
                    wandb.log({"train_loss": loss_val})
            
            pbar.close()
            avg_train_loss = sum(epoch_losses) / len(epoch_losses)
            print(f"Epoch {epoch} Avg Train Loss: {avg_train_loss:.4f}")

            # Validation
            with torch.no_grad():
                for vimg, vlbl in val_loader:
                    vimg = vimg.float()
                    if vimg.max() > 1.0:
                        vx0 = (vimg / 127.5) - 1.0
                    else:
                        vx0 = (vimg * 2.0) - 1.0
                    vx0 = vx0.to(self.device)

                    # Sample t and r for validation from the SAME distribution as training
                    # to ensure the losses are comparable.
                    t = torch.exp(torch.randn((vx0.shape[0],), device=self.device) * 1.2 + (-1.2))
                    t = torch.clamp(t, self.edm.sigma_min, self.edm.sigma_max)
                    r = torch.rand_like(t) * t
                    
                    vloss = self.compute_loss(vx0, r.view(-1, 1, 1, 1), t.view(-1, 1, 1, 1))
                    val_losses.append(vloss.item())
            
            avg_val_loss = sum(val_losses) / len(val_losses)
            print(f"Epoch {epoch} Val Loss: {avg_val_loss:.4f}")
            if use_wandb:
                wandb.log({"val_loss": avg_val_loss, "epoch": epoch})

            # Save Snapshot
            if run_dir:
                os.makedirs(run_dir, exist_ok=True)
                snapshot_path = os.path.join(run_dir, f'pmf-network-epoch-{epoch:03d}.pkl')
                with open(snapshot_path, 'wb') as f:
                    # Save both EDM net (it's what we train)
                    pickle.dump({'net': self.edm.net.cpu()}, f)
                self.edm.net.to(self.device)
                print(f'Snapshot saved to {snapshot_path}')

    def compute_loss(self, x_0, r, t):
        """
        Compute the MeanFlow loss.
        L = E_{x_0, r, t, epsilon} [|| u_theta(x_t, r, t) - (x_t - x_r) / (t - r) ||^2]
        """
        # x_t = h_t * x_0 + sqrt(var_t) * epsilon
        epsilon = torch.randn_like(x_0)
        h_t = self.sde.h(t).view(-1, 1, 1, 1)
        var_t = self.sde.var(t).view(-1, 1, 1, 1)
        x_t = h_t * x_0 + torch.sqrt(var_t) * epsilon

        # x_r = h_r * x_0 + sqrt(var_r) * epsilon (same epsilon)
        h_r = self.sde.h(r).view(-1, 1, 1, 1)
        var_r = self.sde.var(r).view(-1, 1, 1, 1)
        x_r = h_r * x_0 + torch.sqrt(var_r) * epsilon

        # predicted u
        u_pred = self.predict_mean_flow(x_t, r, t)

        # target u = (x_t - x_r) / (t - r)
        u_target = (x_t - x_r) / (t - r + 1e-8)

        loss = torch.mean((u_pred - u_target)**2)
        return loss
