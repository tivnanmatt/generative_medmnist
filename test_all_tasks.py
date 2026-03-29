import os
import torch
import numpy as np
import glob
import tqdm
import medmnist
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from diffusion_models import ElucidatingDiffusionModel
from samplers import DiffusionPosteriorSampler, BayesianDPS
from measurement_likelihood import CenterMasking, GaussianBlur, SuperResolution, NoiseOnly

def main():
    # Use GPU 1 for evaluation since GPU 0 is training
    device = torch.device('cuda:1')
    print(f"Using device: {device}")
    
    # 1. Load Model
    run_dir = 'generative_medmnist/training-runs/chest-mnist-continued'
    snapshots = sorted(glob.glob(os.path.join(run_dir, 'network-snapshot-epoch-*.pkl')))
    if not snapshots:
        run_dir = 'generative_medmnist/training-runs/chest-mnist-full'
        snapshots = sorted(glob.glob(os.path.join(run_dir, 'network-snapshot-epoch-*.pkl')))
    
    network_pkl = snapshots[-1]
    model = ElucidatingDiffusionModel(device=device)
    model.load_model(network_pkl)

    # 2. Get Ground Truth data (ChestMNIST)
    num_samples = 4
    ds = medmnist.ChestMNIST(split='val', size=64, as_rgb=True, download=True)
    images_gt = []
    for i in range(num_samples):
        img_np = np.array(ds[i][0]).transpose(2, 0, 1)
        images_gt.append(torch.from_numpy(img_np).float())
    gt = torch.stack(images_gt).to(device)
    gt_norm = (gt / 127.5 - 1.0)

    # 3. Define Tasks
    # 10x the noise from 0.05 to 0.5 to balance likelihood guidance strength
    tasks = {
        "Inpainting": CenterMasking(mask_size=32, sigma_noise=0.1, device=device),
        "Deblurring": GaussianBlur(kernel_size=11, sigma_blur=2.0, sigma_noise=0.1, device=device),
        "SuperResolution": SuperResolution(factor=4, sigma_noise=0.1, device=device),
        "Denoising": NoiseOnly(sigma_noise=0.1, device=device)
    }

    output_base = 'generative_medmnist/outputs/tasks'
    os.makedirs(output_base, exist_ok=True)

    def denorm(img):
        return (img * 127.5 + 128).clip(0, 255).to(torch.uint8).cpu().numpy()

    for task_name, likelihood in tasks.items():
        print(f"\nProcessing Task: {task_name}")
        y = likelihood.sample(gt_norm, torch.tensor(0.0))
        
        # # Setup Sampler
        # sampler = DiffusionPosteriorSampler(
        #     model, likelihood, method='heun',
        #     langevin_rate=1.0
        # )

        sampler = BayesianDPS(
            model, likelihood, method='euler',
            langevin_rate=1.0, inner_steps=5
        )
                
        # Time steps
        num_steps = 64
        step_indices = torch.arange(num_steps, dtype=torch.float64, device=device)
        t_steps = (model.sigma_max ** (1 / model.rho) + step_indices / (num_steps - 1) * (model.sigma_min ** (1 / model.rho) - model.sigma_max ** (1 / model.rho))) ** model.rho
        t_steps = torch.cat([model.net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])

        # Initial noise
        x_next = torch.randn_like(gt_norm).to(torch.float64) * t_steps[0]
        
        # Prepare display components for video
        gt_disp = denorm(gt_norm)
        y_disp = denorm(y)

        frames = []
        fig, ax = plt.subplots(figsize=(6, 8))
        ax.axis('off')
        fig.patch.set_facecolor('black')

        # Capture frame 0: Pure Noise (visualize initial x_t)
        x_disp = denorm(x_next)
        rows = []
        for j in range(num_samples):
            row = np.concatenate([gt_disp[j].transpose(1, 2, 0), y_disp[j].transpose(1, 2, 0), x_disp[j].transpose(1, 2, 0)], axis=1)
            rows.append(row)
        frame_img = np.concatenate(rows, axis=0)
        title_text = f"{task_name} | Step 0 | Sigma: {t_steps[0].item():.3f}"
        ttl = ax.text(0.5, 1.05, title_text, transform=ax.transAxes, ha='center', color='white', fontsize=12)
        im = ax.imshow(frame_img, animated=True)
        frames.append([im, ttl])

        for i in tqdm.trange(len(t_steps) - 1):
            t_cur = t_steps[i]
            t_next = t_steps[i+1]
            
            # Use the refactored step function
            x_next, x0_est = sampler.step(y, x_next, t_cur, t_next, guidance_scale=1.0)

            # Build frame with the x_t resulting from this step
            x_disp = denorm(x_next)
            rows = []
            for j in range(num_samples):
                row = np.concatenate([gt_disp[j].transpose(1, 2, 0), y_disp[j].transpose(1, 2, 0), x_disp[j].transpose(1, 2, 0)], axis=1)
                rows.append(row)
            frame_img = np.concatenate(rows, axis=0)
            
            title_text = f"{task_name} | Step {i+1} | Sigma: {t_next.item():.3f}"
            ttl = ax.text(0.5, 1.05, title_text, transform=ax.transAxes, ha='center', color='white', fontsize=12)
            im = ax.imshow(frame_img, animated=True)
            frames.append([im, ttl])

        video_path = os.path.join(output_base, f"{task_name.lower()}_dps.mp4")
        ani = animation.ArtistAnimation(fig, frames, interval=100, blit=True)
        ani.save(video_path, writer='ffmpeg', savefig_kwargs={'facecolor': 'black'})
        plt.close()
        print(f"Saved {video_path}")

if __name__ == "__main__":
    main()