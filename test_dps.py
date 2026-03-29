import os
import sys
import torch
import numpy as np
import PIL.Image
import glob
import tqdm
import medmnist
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from diffusion_models import ElucidatingDiffusionModel
from samplers import DiffusionPosteriorSampler
from measurement_likelihood import CenterMasking

def main():
    # Use GPU 1 as requested
    device = torch.device('cuda:1') if torch.cuda.is_available() else torch.device('cuda:0')
    print(f"Using device: {device}")
    
    # 1. Load Model
    run_dir = 'generative_medmnist/training-runs/chest-mnist-continued'
    snapshots = sorted(glob.glob(os.path.join(run_dir, 'network-snapshot-epoch-*.pkl')))
    if not snapshots:
        run_dir = 'generative_medmnist/training-runs/chest-mnist-full'
        snapshots = sorted(glob.glob(os.path.join(run_dir, 'network-snapshot-epoch-*.pkl')))
    
    network_pkl = snapshots[-1]
    print(f'Loading snapshot: {network_pkl}')
    model = ElucidatingDiffusionModel(device=device)
    model.load_model(network_pkl)

    # 2. Get Ground Truth data (ChestMNIST)
    num_samples = 4 # We will show 4 instances side-by-side
    ds = medmnist.ChestMNIST(split='val', size=64, as_rgb=True, download=True)
    images_gt = []
    for i in range(num_samples):
        img_np = np.array(ds[i][0]).transpose(2, 0, 1) # HWC -> CHW
        images_gt.append(torch.from_numpy(img_np).float())
    gt = torch.stack(images_gt).to(device)
    gt_norm = (gt / 127.5 - 1.0) # GT normalized to [-1, 1]

    # 3. Setup Likelihood and Measurement
    likelihood = CenterMasking(noise_std=0.01, device=device)
    y = likelihood.sample(gt_norm, torch.tensor(0.01)) # Masked version of GT

    # 4. Setup Sampler and Time steps
    num_steps = 50
    post_sampler = DiffusionPosteriorSampler(
        model, 
        likelihood, 
        method='heun',
        S_churn=40.0,
        S_min=0.05,
        S_max=50.0,
        S_noise=1.003
    )
    
    step_indices = torch.arange(num_steps, dtype=torch.float64, device=device)
    t_steps = (model.sigma_max ** (1 / model.rho) + step_indices / (num_steps - 1) * (model.sigma_min ** (1 / model.rho) - model.sigma_max ** (1 / model.rho))) ** model.rho
    t_steps = torch.cat([model.net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])

    # 5. Iterative Reconstruction for Video
    output_dir = 'generative_medmnist/outputs/test_dps'
    os.makedirs(output_dir, exist_ok=True)
    video_path = os.path.join(output_dir, 'posterior_sampling.mp4')
    
    frames = []
    fig, ax = plt.subplots(figsize=(6, 8))
    ax.axis('off')

    def denorm(img):
        return (img * 127.5 + 128).clip(0, 255).to(torch.uint8).cpu().numpy()

    def make_frame_image(gt_norm, y, x_current):
        gt_disp = denorm(gt_norm)
        y_disp = denorm(y)
        x_disp = denorm(x_current)
        
        rows = []
        for i in range(num_samples):
            # Show GT | Measurement | Recon
            row = np.concatenate([
                gt_disp[i].transpose(1, 2, 0),
                y_disp[i].transpose(1, 2, 0),
                x_disp[i].transpose(1, 2, 0)
            ], axis=1)
            rows.append(row)
        return np.concatenate(rows, axis=0)

    print("Running DPS and recording video...")
    x_next = torch.randn([num_samples, 3, 64, 64], device=device).to(torch.float64) * t_steps[0]
    
    for i in tqdm.trange(len(t_steps) - 1):
        t_cur = t_steps[i]
        t_next = t_steps[i+1]
        
        # --- Stochastic Churn ---
        gamma = min(post_sampler.S_churn / num_steps, np.sqrt(2) - 1) if post_sampler.S_min <= t_cur <= post_sampler.S_max else 0
        t_hat = t_cur + gamma * t_cur
        
        if gamma > 0:
            eps = torch.randn_like(x_next) * post_sampler.S_noise
            x_hat = x_next + (t_hat**2 - t_cur**2).sqrt() * eps
        else:
            x_hat = x_next

        # 1. Prediction for Guidance and Prior
        x_in = x_hat.detach().to(torch.float32).requires_grad_(True)
        x0_curr = model.predict_x0(x_in, t_hat.to(torch.float32))
        
        # Measure log-likelihood
        log_p_y_given_x0 = likelihood.log_prob(y, x0_curr, t_hat)
        
        # Gradient of log-likelihood with respect to current x_t
        guidance_grad = torch.autograd.grad(log_p_y_given_x0.sum(), x_in)[0].to(torch.float64)
        
        # Combine prior score and guidance
        x0_est = x0_curr.detach().to(torch.float64)
        d_prior = (x_hat - x0_est) / t_hat
        d_total = d_prior - (t_hat * guidance_grad) 
        
        x_next = x_hat + (t_next - t_hat) * d_total
        
        # Heun correction
        if post_sampler.method == 'heun' and t_next > 0:
            x0_est_next = model.predict_x0(x_next.to(torch.float32), t_next.to(torch.float32)).to(torch.float64)
            d_prime = (x_next - x0_est_next) / t_next - (t_next * guidance_grad)
            x_next = x_hat + (t_next - t_hat) * (0.5 * d_total + 0.5 * d_prime)

        # Visualize x_next (x_t) for the third column to show noisy state
        frame_img = make_frame_image(gt_norm, y, x_next)
        
        # Add title with time step information
        title_text = f"Step {i+1}/{len(t_steps)-1} | Sigma: {t_cur.item():.3f} -> {t_next.item():.3f}"
        ttl = ax.text(0.5, 1.05, title_text, transform=ax.transAxes, ha='center', fontsize=12, color='white')
        
        im = ax.imshow(frame_img, animated=True)
        frames.append([im, ttl])

    # Ensure background is black for white text visibility
    fig.patch.set_facecolor('black')
    ani = animation.ArtistAnimation(fig, frames, interval=100, blit=True)
    ani.save(video_path, writer='ffmpeg', savefig_kwargs={'facecolor': 'black'})
    plt.close()
    print(f"Video saved to: {video_path}")
    print(f"Video saved to: {video_path}")

if __name__ == "__main__":
    main()
