import torch
import numpy as np
import tqdm
from stochastic_differential_equation import EDMSDE

class UnconditionalDiffusionSampler:
    """
    Standard sampler for diffusion models.
    Can perform ODE or SDE sampling depending on the langevin_rate.
    """
    def __init__(self, model, method='heun', langevin_rate=0.0):
        self.model = model
        self.method = method
        self.langevin_rate = langevin_rate
        self.sde = model.sde

    def sample(self, x_T, sigma_schedule, labels=None):
        """
        Reverse sampling using the StochasticDifferentialEquation framework.
        """
        device = x_T.device
        x_next = x_T.to(torch.float64)
        langevin_rate = self.langevin_rate
        
        # Define the score function for the sampler using the diffusion model's method
        def score_fn(x, t):
            return self.model.predict_score_x_t(x.to(torch.float32), t.to(torch.float32), labels).to(torch.float64)

        # Get the Anderson Reverse SDE (standard reverse SDE)
        # Note: if langevin_rate=0, it becomes the Probability Flow ODE
        anderson_sde = self.sde.get_anderson_SDE(score_fn, langevin_rate=langevin_rate)

        for i in tqdm.tqdm(range(len(sigma_schedule) - 1), desc="Unconditional Sampling"):
            t_cur = sigma_schedule[i].to(device)
            t_next = sigma_schedule[i+1].to(device)
            dt = t_next - t_cur 
            
            # Step using the SDE object with chosen method
            x_next = anderson_sde.step(x_next, t_cur, dt, method=self.method)
                
        return x_next.to(torch.float32)

class DiffusionPosteriorSampler:
    """
    Sample from a posterior distribution p(x|y) using a diffusion model p(x) and likelihood p(y|x).
    score_posterior = score_prior + score_likelihood
    """
    def __init__(self, model, likelihood_model, method='heun', langevin_rate=1.0):
        self.model = model
        self.likelihood = likelihood_model
        self.method = method
        self.langevin_rate = langevin_rate
        self.sde = model.sde

    def step(self, y, x_t, t_cur, t_next, labels=None, guidance_scale=1.0):
        """
        Perform a single reverse step for the posterior p(x|y).
        Returns x_next and x0_est (for visualization/monitoring).
        """
        device = x_t.device
        dt = t_next - t_cur

        # Define the score function for this specific step (closure over y and guidance_scale)
        def score_fn_posterior(x, t):
            # Compute Prior Score
            x_v = x.detach().to(torch.float32).requires_grad_(True)
            score_prior = self.model.predict_score_x_t(x_v, t.to(torch.float32), labels)
            
            # Compute Likelihood Score (grad log p(y|x))
            # Use Tweedie's formula to get x0 from the prior score
            x0_curr = self.sde.tweedie_x0(x_v, t, score_prior)
            log_p = self.likelihood.log_prob(y, x0_curr, t)
            score_likelihood = torch.autograd.grad(log_p.sum(), x_v)[0].to(torch.float64)
            
            # Adaptive Guidance Scale: normalize likelihood score by the ratio of norms
            norm_prior = torch.linalg.norm(score_prior.reshape(score_prior.shape[0], -1), dim=-1).mean()
            norm_likelihood = torch.linalg.norm(score_likelihood.reshape(score_likelihood.shape[0], -1), dim=-1).mean()
            
            # Avoid division by zero
            adaptive_scale = guidance_scale * (norm_prior / (norm_likelihood + 1e-8))
            
            return score_prior.to(torch.float64) + adaptive_scale * score_likelihood

        # Get the Anderson Reverse SDE for this step
        anderson_sde = self.sde.get_anderson_SDE(score_fn_posterior, langevin_rate=self.langevin_rate)

        # Step toward the target t_next with chosen method
        x_next = anderson_sde.step(x_t.to(torch.float64), t_cur, dt, method=self.method)
        
        # Also return the x0 estimate from the starting point for visualization
        with torch.no_grad():
            s_prior = self.model.predict_score_x_t(x_t.to(torch.float32), t_cur.to(torch.float32), labels)
            x0_est = self.sde.tweedie_x0(x_t, t_cur, s_prior)

        return x_next.to(torch.float32), x0_est.to(torch.float32)

    def sample(self, y, x_T, sigma_schedule, labels=None, guidance_scale=1.0):
        """
        Reverse sampling using for the Posterior using the SDE framework.
        """

class MeanFlowSampler:
    """
    Sampler for MeanFlow models.
    Unlike standard diffusion, it uses deterministic steps:
    x_r = x_t - (t - r) * u(x_t, t, r)
    where u(x_t, t, r) is the mean flow velocity.
    Supports one-step (r=0) and multi-step sampling.
    """
    def __init__(self, meanflow_model):
        self.mf = meanflow_model
        self.device = meanflow_model.device

    def sample(self, x_T, t_start=1.0, num_steps=1, labels=None):
        """
        Perform reverse MeanFlow sampling from noise.
        If num_steps=1, it performs a single large jump to r=0.
        If num_steps > 1, it takes smaller steps along the flow.
        """
        x_next = x_T.to(self.device).to(torch.float32)
        
        # Define the time schedule from t_start to 0
        t_steps = torch.linspace(t_start, 0.0, num_steps + 1, device=self.device)
        
        for i in range(num_steps):
            t_cur = t_steps[i]
            t_next = t_steps[i+1]
            
            # The MeanFlow prediction u(x_t, t, r) is the ESTIMATE of x_r
            # For one-step: x_0 = mf.forward(x_T, T, 0)
            # For multi-step: we can treat the output as the target for that step
            x_next = self.mf.forward(x_next, t_cur, t_next, labels=labels)
            
        return x_next

        device = x_T.device
        x_next = x_T.to(torch.float32)
        
        for i in tqdm.tqdm(range(len(sigma_schedule) - 1), desc="Posterior Sampling"):
            t_cur = sigma_schedule[i].to(device)
            t_next = sigma_schedule[i+1].to(device)
            
            x_next, _ = self.step(y, x_next, t_cur, t_next, labels=labels, guidance_scale=guidance_scale)

        return x_next.to(torch.float32)

class BayesianDPS:
    """
    Sample from a posterior distribution p(x|y) by fusion of the Gaussian prior p(x0 | xt)
    with the measurement likelihood p(y | x0).
    
    This corresponds to solving:
    x0_opt = argmax_x0 [ log p(x0 | x_t) + log p(y | x0) ]
    where p(x0 | x_t) approx N(E[x0 | x_t], v_t * I).
    
    Then the posterior score is derived via reverse Tweedie's:
    score_posterior = (h_t * x0_opt - x_t) / v_t
    """
    def __init__(self, model, likelihood_model, method='heun', langevin_rate=1.0, inner_steps=5):
        self.model = model
        self.likelihood = likelihood_model
        self.method = method
        self.langevin_rate = langevin_rate
        self.inner_steps = inner_steps
        self.sde = model.sde

    def step(self, y, x_t, t_cur, t_next, labels=None, guidance_scale=1.0):
        """
        Perform a single reverse step by finding the MAP x0 first.
        """
        device = x_t.device
        dt = t_next - t_cur

        def score_fn_bayesian(x, t):
            # If t is 0, we can't really compute a score or update anything.
            # Just return zero score to keep things moving if we accidentally hit 0.
            if t <= 1e-6:
                return torch.zeros_like(x).to(torch.float64)

            # 1. Get the current Clean Estimate (Prior mean)
            x_v = x.detach().to(torch.float32)
            # We need the score to get the mean via Tweedie
            score_prior = self.model.predict_score_x_t(x_v, t.to(torch.float32), labels)
            x0_prior_mean = self.sde.tweedie_x0(x_v, t, score_prior).detach()
            
            # 2. Extract SDE parameters for the Gaussian Prior
            h_t = self.sde.h(t)
            var_t = self.sde.var(t)
            
            # Fix instability at sigma=0: add a small floor to the variance
            # Models always have some residual uncertainty (observation noise, modeling error)
            var_t_safe = var_t + 1e-4

            # 3. Inner Optimization Loop to find MAP x0
            x0_curr = x0_prior_mean.clone().requires_grad_(True)
            optimizer = torch.optim.LBFGS([x0_curr], lr=1.0, max_iter=self.inner_steps, history_size=5)

            def closure():
                optimizer.zero_grad()
                # Prior term: -0.5 * ||x0 - x0_prior||^2 / var_t_safe
                prior_loss = 0.5 * torch.sum((x0_curr - x0_prior_mean)**2) / var_t_safe
                # Likelihood term
                log_p_likelihood = self.likelihood.log_prob(y, x0_curr, t)
                # Combined objective (negative for minimization)
                loss = -(log_p_prior + guidance_scale * log_p_likelihood.sum())
                loss.backward()
                return loss

            optimizer.step(closure)
            x0_map = x0_curr.detach()

            # 4. Derive Posterior Score via Reverse Tweedie
            # score = (ht * x0 - xt) / vt_safe
            score_posterior = (h_t * x0_map - x.to(torch.float32)) / v_t_safe
            
            return score_posterior.to(torch.float64)

        # Get the Anderson Reverse SDE
        anderson_sde = self.sde.get_anderson_SDE(score_fn_bayesian, langevin_rate=self.langevin_rate)

        # If t_cur is already very small, just return x_t as x_next
        if t_cur <= 1e-6:
            with torch.no_grad():
                s_p = self.model.predict_score_x_t(x_t.to(torch.float32), t_cur.to(torch.float32), labels)
                x0_est = self.sde.tweedie_x0(x_t.to(torch.float32), t_cur.to(torch.float32), s_p)
            return x_t.to(torch.float32), x0_est.to(torch.float32)

        # Step toward the target t_next
        x_next = anderson_sde.step(x_t.to(torch.float64), t_cur, dt, method=self.method)
        
        # We can return the MAP x0 we just found as the visualization estimate
        # Re-estimate score locally to avoid extra computation where possible
        with torch.no_grad():
            s_final = score_fn_bayesian(x_t, t_cur)
            x0_est = self.sde.tweedie_x0(x_t.to(torch.float32), t_cur.to(torch.float32), s_final.to(torch.float32))

        return x_next.to(torch.float32), x0_est.to(torch.float32)

    def sample(self, y, x_T, sigma_schedule, labels=None, guidance_scale=1.0):
        """
        Reverse sampling using the Bayesian MAP framework.
        """
        device = x_T.device
        x_next = x_T.to(torch.float32)
        
        for i in tqdm.tqdm(range(len(sigma_schedule) - 1), desc="Bayesian Sampling"):
            t_cur = sigma_schedule[i].to(device)
            t_next = sigma_schedule[i+1].to(device)
            
            x_next, _ = self.step(y, x_next, t_cur, t_next, labels=labels, guidance_scale=guidance_scale)

        return x_next.to(torch.float32)
