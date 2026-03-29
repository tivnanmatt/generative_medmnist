import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class MeasurementLikelihood(nn.Module):
    """
    Base class for measurement likelihood models in the form p(y|x).
    $y = f(x) + n$ where $n$ is noise.
    """
    def __init__(self, device=torch.device('cuda:0')):
        super().__init__()
        self.device = device

    def log_prob(self, y, x, var_t):
        """
        Compute log p(y|x) at noise level var_t.
        """
        raise NotImplementedError

    def sample(self, x, var_t):
        """
        Sample y from p(y|x).
        """
        raise NotImplementedError

    def score(self, y, x, var_t):
        """
        Compute grad_x log p(y|x).
        """
        x_in = x.detach().requires_grad_(True)
        with torch.enable_grad():
            lp = self.log_prob(y, x_in, var_t)
            grad = torch.autograd.grad(lp.sum(), x_in)[0]
        return grad

class GaussianMeasurementLikelihood(MeasurementLikelihood):
    """
    p(y|x) = N(y | mu_fn(x), var_fn(var_t))
    """
    def __init__(self, mu_fn, sigma_noise=0.01, device=torch.device('cuda:0')):
        super().__init__(device)
        self.mu_fn = mu_fn
        self.sigma_noise = sigma_noise

    def log_prob(self, y, x, sigma_t):
        mu = self.mu_fn(x)
        # Variance decomposition for DPS: sigma_y^2 = sigma_noise^2
        # Some implementations use sigma_t^2 + sigma_noise^2, 
        # but DPS typically evaluates at x0_est, so we use sigma_noise.
        var = self.sigma_noise**2
        return -0.5 * torch.sum((y - mu)**2 / var, dim=[1,2,3])

    def sample(self, x, sigma_t):
        mu = self.mu_fn(x)
        return mu + torch.randn_like(mu) * self.sigma_noise

class CenterMasking(GaussianMeasurementLikelihood):
    def __init__(self, mask_size=32, sigma_noise=0.01, device=torch.device('cuda:0')):
        self.mask_size = mask_size
        def mu_fn(x):
            mask = torch.ones_like(x)
            h, w = x.shape[-2:]
            mask[:, :, (h-self.mask_size)//2:(h+self.mask_size)//2, (w-self.mask_size)//2:(w+self.mask_size)//2] = 0
            return x * mask
        super().__init__(mu_fn, sigma_noise, device)

class GaussianBlur(GaussianMeasurementLikelihood):
    def __init__(self, kernel_size=61, sigma_blur=3.0, sigma_noise=0.01, device=torch.device('cuda:0')):
        self.kernel_size = kernel_size
        self.sigma_blur = sigma_blur
        
        # Create Gaussian kernel
        x = torch.linspace(- (kernel_size // 2), kernel_size // 2, kernel_size)
        gauss = torch.exp(-x**2 / (2 * sigma_blur**2))
        kernel_2d = gauss[:, None] * gauss[None, :]
        kernel_2d /= kernel_2d.sum()
        self.kernel = kernel_2d[None, None, :, :].repeat(3, 1, 1, 1).to(device)

        def mu_fn(x):
            return F.conv2d(x.to(self.kernel.dtype), self.kernel, groups=3, padding=self.kernel_size // 2)
        
        super().__init__(mu_fn, sigma_noise, device)

class SuperResolution(GaussianMeasurementLikelihood):
    def __init__(self, factor=4, sigma_noise=0.01, device=torch.device('cuda:0')):
        self.factor = factor
        def mu_fn(x):
            return F.interpolate(F.avg_pool2d(x, self.factor), scale_factor=self.factor, mode='nearest')
        super().__init__(mu_fn, sigma_noise, device)

class NoiseOnly(GaussianMeasurementLikelihood):
    def __init__(self, sigma_noise=0.1, device=torch.device('cuda:0')):
        def mu_fn(x):
            return x
        super().__init__(mu_fn, sigma_noise, device)

class AdditiveWhiteNoise(GaussianMeasurementLikelihood):
    """
    Adds Gaussian noise (Denoising task).
    """
    def __init__(self, noise_std=0.1, device=torch.device('cuda:0')):
        def mu_fn(x):
            return x
        
        def var_fn(var_t):
            return torch.full((1,), noise_std**2, device=device)
            
        super().__init__(mu_fn, var_fn, device)
