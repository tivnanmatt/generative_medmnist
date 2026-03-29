import os
import sys
import torch
import numpy as np
import PIL.Image
import glob
from diffusion_models import ElucidatingDiffusionModel

def main():
    device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
    
    # 1. Find the most recent fine-tuned model
    run_dir = '/workspace/generative_medmnist/training-runs/chest-mnist-full'
    snapshots = sorted(glob.glob(os.path.join(run_dir, 'network-snapshot-epoch-*.pkl')))
    if not snapshots:
        print("No snapshots found in " + run_dir)
        return
    
    network_pkl = snapshots[-1]
    print(f'Using most recent snapshot: {network_pkl}')

    # 2. Initialize the Wrapper and load the model
    # We need to make sure 'edm' is in the path for the wrapper to work
    # (The wrapper already tries to handle this, but let's be safe)
    from stochastic_differential_equation import EDMSDE
    sde = EDMSDE()
    model = ElucidatingDiffusionModel(sde=sde, device=device)
    model.load_model(network_pkl)

    # 3. Generate Unconditional Samples
    num_samples = 16
    print(f"Generating {num_samples} unconditional samples...")
    
    # Latents are standard normal for EDM starting point
    # EDM sampler scales them by sigma_max internally
    latents = torch.randn([num_samples, 3, 64, 64], device=device)
    
    # Time step discretization logic
    num_steps = 18
    sigma_min = 0.002
    sigma_max = 80
    rho = 7
    step_indices = torch.arange(num_steps, dtype=torch.float64, device=device)
    t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    t_steps = torch.cat([model.net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])

    # Sample using the simpler interface
    # labels=None defaults to zeros in the wrapper
    images = model.sample(latents, t_steps)
    
    # 4. Post-process and Save
    images = (images * 127.5 + 128).clip(0, 255).to(torch.uint8).cpu().numpy()
    
    output_dir = 'generative_medmnist/outputs/wrapper_samples'
    os.makedirs(output_dir, exist_ok=True)
    
    # Save a grid
    grid_rows = 4
    grid_cols = 4
    combined_rows = []
    for r in range(grid_rows):
        row = np.concatenate([images[r*grid_cols + c].transpose(1, 2, 0) for c in range(grid_cols)], axis=1)
        combined_rows.append(row)
    full_grid = np.concatenate(combined_rows, axis=0)
    
    grid_img = PIL.Image.fromarray(full_grid, 'RGB')
    grid_path = os.path.join(output_dir, 'unconditional_samples.png')
    grid_img.save(grid_path)
    
    print(f"Samples saved to: {grid_path}")

if __name__ == "__main__":
    main()
