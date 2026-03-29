import torch
import numpy as np



class OrdinaryDifferentialEquation:
    """dx_t = f(x_t, t) dt"""
    def __init__(self, f_func):
        self._f_func = f_func
        
    def f(self, x, t):
        return self._f_func(x, t)

    def step(self, x, t, dt):
        """Euler step for ODE."""
        return x + self.f(x, t) * dt

class StochasticDifferentialEquation:
    """
    General SDE formulation: dx_t = f(x_t, t) dt + g(t) dw_t.
    """
    def f(self, x, t):
        """Drift coefficient f(x, t)."""
        raise NotImplementedError

    def g(self, t):
        """Diffusion coefficient g(t)."""
        raise NotImplementedError

    def step(self, x, t, dt, method='euler'):
        """
        Generalized step for SDE: x_{t+dt} = x_t + f(x, t) dt + g(t) dw.
        Supports 'euler' (Euler-Maruyama) and 'heun' (2nd order correction).
        """
        f_cur = self.f(x, t)
        g_cur = self.g(t)
        
        # Diffusion term (shared for both methods)
        noise = torch.randn_like(x)
        diffusion = g_cur * torch.sqrt(torch.abs(dt)) * noise
        
        if method == 'euler':
            return x + f_cur * dt + diffusion
            
        elif method == 'heun':
            # 1. Predict next x using Euler
            x_pred = x + f_cur * dt + diffusion
            
            # 2. Compute drift at predicted location
            t_next = t + dt
            f_next = self.f(x_pred, t_next)
            
            # 3. Correct drift (average of current and next)
            # Standard Heun for SDEs typically only corrects the drift term
            return x + 0.5 * (f_cur + f_next) * dt + diffusion
        else:
            raise ValueError(f"Unknown integration method: {method}")

    def get_anderson_SDE(self, score_fn, langevin_rate=1.0):
        """
        Returns a StochasticDifferentialEquation representing the Anderson Reverse SDE.
        dx = [f(x, t) - 0.5 * (1 + langevin_rate^2) * g(t)^2 * score(x, t)] dt + langevin_rate * g(t) * dw
        """
        parent_sde = self
        class AndersonReverseSDE(StochasticDifferentialEquation):
            def f(self, x, t):
                f_t = parent_sde.f(x, t)
                g_t = parent_sde.g(t)
                return f_t - 0.5 * (1.0 + langevin_rate**2) * (g_t ** 2) * score_fn(x, t)
            def g(self, t):
                g_t = parent_sde.g(t)
                return langevin_rate * g_t
        return AndersonReverseSDE()

    def get_langevin_SDE(self, score_fn, langevin_rate=1.0, multiply_g_t=False):
        """
        Returns a StochasticDifferentialEquation representing Langevin Dynamics on x_t.
        dx = [0.5 * rate^2 * score(x, t)] dt + rate * dw
        """
        parent_sde = self
        class LangevinDynamicsSDE(StochasticDifferentialEquation):
            def f(self, x, t):
                rate = langevin_rate * (parent_sde.g(t)) if multiply_g_t else langevin_rate
                return 0.5 * (rate**2) * score_fn(x, t)
            def g(self, t):
                rate = langevin_rate * (parent_sde.g(t)) if multiply_g_t else langevin_rate
                return torch.as_tensor(rate)
        return LangevinDynamicsSDE()

    def get_flow_ODE(self, score_fn):
        """
        Returns an ProbabilityFlowODE representing the Probability Flow ODE.
        dx = [f(x, t) - 0.5 * g(t)^2 * score(x, t)] dt
        """
        parent_sde = self
        class ProbabilityFlowODE(OrdinaryDifferentialEquation):
            def __init__(self):
                def flow_drift(x, t):
                    f_val = parent_sde.f(x, t)
                    g_t = parent_sde.g(t)
                    return f_val - 0.5 * (g_t ** 2) * score_fn(x, t)
                super().__init__(flow_drift)
        return ProbabilityFlowODE()

class LinearSDE(StochasticDifferentialEquation):
    """
    Linear SDE: dx_t = f_t x_t dt + g_t dw_t.
    Allows for closed-form marginals p(x_t | x_0) and Tweedie's formula.
    """
    def f_coeff(self, t):
        """Scalar drift coefficient f_t where f(x, t) = f_t * x."""
        raise NotImplementedError

    def f(self, x, t):
        return self.f_coeff(t) * x

    def h(self, t):
        """Mean scaling factor h_t = exp(int_0^t f_s ds)."""
        raise NotImplementedError

    def var(self, t):
        """Variance factor var_t."""
        raise NotImplementedError

    def tweedie_x0(self, x_t, t, score):
        """
        Tweedie's formula for Linear SDE:
        E[x_0 | x_t] = (x_t + var_t * score) / h_t
        """
        h_t = self.h(t)
        var_t = self.var(t)
        if isinstance(var_t, torch.Tensor):
            var_t = var_t.view(-1, 1, 1, 1)
        if isinstance(h_t, torch.Tensor):
            h_t = h_t.view(-1, 1, 1, 1)
        return (x_t + var_t * score) / h_t

    def sample_x_t_given_x_0(self, x_0, t):
        """Sample x_t ~ N(h_t x_0, var_t I)."""
        h_t = self.h(t)
        var_t = self.var(t)
        eps = torch.randn_like(x_0)
        return h_t * x_0 + torch.sqrt(var_t) * eps

    def sample_x_t_given_x_r(self, x_r, r, t):
        """
        Sample x_t | x_r ~ N( (h_t/h_r) x_r, (var_t - (h_t/h_r)^2 var_r) I ).
        r < t
        """
        h_r = self.h(r)
        h_t = self.h(t)
        var_r = self.var(r)
        var_t = self.var(t)
        
        ratio = h_t / h_r
        mean = ratio * x_r
        var = var_t - (ratio ** 2) * var_r
        eps = torch.randn_like(x_r)
        return mean + torch.sqrt(var) * eps

class OptimalTransportSDE(LinearSDE):
    """
    SDE for p(x_t | x_0) = N(x_t; (1-t)x_0, t I)
    This is the standard Flow Matching / Optimal Transport convention:
    At t=0: x_0 ~ p_data (h=1, v=0)
    At t=1: x_1 ~ N(0, I)   (h=0, v=1)
    
    Theorem 1 coefficients for h_t = 1-t and v_t = t:
    f_t = (d/dt h_t) / h_t = -1 / (1-t)
    g_t = sqrt(d/dt v_t - 2 * f_t * v_t) = sqrt(1 + 2t/(1-t)) = sqrt(1 / (1-t))
    """
    def f_coeff(self, t):
        return -1.0 / (1.0 - t + 1e-6)

    def g(self, t):
        # g_t^2 = 1 / (1-t)
        if isinstance(t, torch.Tensor):
            return torch.sqrt(1.0 / (1.0 - t + 1e-6))
        return np.sqrt(1.0 / (1.0 - t + 1e-6))

    def h(self, t):
        return 1.0 - t

    def var(self, t):
        return t

class EDMSDE(LinearSDE):
    """
    EDM (Karras et al. 2022) formulation.
    Forward: dx_t = sqrt(dv(t)/dt) dw_t  (f_t = 0)
    h_t = 1
    v_t = t^2
    """
    def f_coeff(self, t):
        if isinstance(t, torch.Tensor):
            return torch.zeros_like(t)
        return 0.0

    def g(self, t):
        # g_t^2 = dv(t)/dt. If v(t)=t^2, g_t^2 = 2t.
        return torch.sqrt(2.0 * t)

    def h(self, t):
        if isinstance(t, torch.Tensor):
            return torch.ones_like(t)
        return 1.0

    def var(self, t):
        return t ** 2
