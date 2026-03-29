import os
import sys
import torch
import numpy as np
import PIL.Image
import glob
import tqdm
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from diffusion_models import ElucidatingDiffusionModel
from samplers import UnconditionalDiffusionSampler

def main():
    # Use GPU 1 as requested
    device = torch.device('cuda:1') if torch.cuda.device_count() > 1 else torch.device('cuda:0')
    print(f"Using device: {device}")
    
    # 1. Load the model
    run_dir = 'generative_medmnist/training-runs/chest-mnist-continued'
    snapshots = sorted(glob.glob(os.path.join(run_dir, 'network-snapshot-epoch-*.pkl')))
    if not snapshots:
        run_dir = 'generative_medmnist/training-runs/chest-mnist-full'
        snapshots = sorted(glob.glob(os.path.join(run_dir, 'network-snapshot-epoch-*.pkl')))
    
    network_pkl = snapshots[-1]
    print(f'Loading snapshot: {network_pkl}')
    model = ElucidatingDiffusionModel(device=device)
    model.load_model(network_pkl)

    # 2. Setup Sampler
    num_samples = 16
    num_steps = 64
    # Use Langevin rate instead of stochastic churn
    sampler = UnconditionalDiffusionSampler(
        model, 
        method='euler',
        langevin_rate=1.0
    )
    
    # Time steps (EDM style)
    step_indices = torch.arange(num_steps, dtype=torch.float64, device=device)
    t_steps = (model.sigma_max ** (1 / model.rho) + step_indices / (num_steps - 1) * (model.sigma_min ** (1 / model.rho) - model.sigma_max ** (1 / model.rho))) ** model.rho
    t_steps = torch.cat([model.net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])

    # 3. Generate samples
    print(f"Generating {num_samples} samples and recording reverse diffusion...")
    x_T = torch.randn([num_samples, 3, 64, 64], device=device)
    x_next = x_T.to(torch.float64) * t_steps[0]
    
    output_dir = 'generative_medmnist/outputs/test_unconditional'
    os.makedirs(output_dir, exist_ok=True)
    video_path = os.path.join(output_dir, 'reverse_diffusion.mp4')
    
    frames = []
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.axis('off')

    def get_grid_image(images):
        imgs = (images * 127.5 + 128).clip(0, 255).to(torch.uint8).cpu().numpy()
        grid_rows = 4
        grid_cols = 4
        combined_rows = []
        for r in range(grid_rows):
            row = np.concatenate([imgs[r*grid_cols + c].transpose(1, 2, 0) for c in range(grid_cols)], axis=1)
            combined_rows.append(row)
        full_grid = np.concatenate(combined_rows, axis=0)
        return full_grid

    for i in tqdm.trange(len(t_steps) - 1):
        t_cur = t_steps[i]
        t_next = t_steps[i+1]
        
        with torch.no_grad():
            if sampler.langevin_rate > 0:
                gamma = min(sampler.langevin_rate / num_steps, np.sqrt(2) - 1)
                t_hat = t_cur + gamma * t_cur
                eps = torch.randn_like(x_next)
                x_hat = x_next + (t_hat**2 - t_cur**2).sqrt() * eps
            else:
                t_hat = t_cur
                x_hat = x_next

            # Predict denoised x0 at t_hat
            x0_est = model.predict_x0(x_hat.to(torch.float32), t_hat.to(torch.float32)).to(torch.float64)
            d_cur = (x_hat - x0_est) / t_hat
            
            # Euler update
            x_next = x_hat + (t_next - t_hat) * d_cur
            
            # Heun correction
            if sampler.method == 'heun' and t_next > 0:
                x0_est_next = model.predict_x0(x_next.to(torch.float32), t_next.to(torch.float32)).to(torch.float64)
                d_prime = (x_next - x0_est_next) / t_next
                x_next = x_hat + (t_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)
        
        # Visualize x_next (x_t) instead of the x0_est to show the actual noisy trajectory
        grid_img = get_grid_image(x_next)
        
        # Add title with time step information
        title_text = f"Step {i+1}/{len(t_steps)-1} | Sigma: {t_cur.item():.3f} -> {t_next.item():.3f}"
        ttl = ax.text(0.5, 1.05, title_text, transform=ax.transAxes, ha='center', fontsize=12, color='white')
        
        im = ax.imshow(grid_img, animated=True)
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
