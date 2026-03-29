import os
import sys
import torch
import numpy as np
import pickle
import PIL.Image
import medmnist
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from torch.utils.data import DataLoader
import tqdm
# Append EDM to path
sys.path.append(os.path.join(os.getcwd(), 'generative_medmnist', 'edm'))
import dnnlib
from training.dataset import Dataset

# --- MedMNIST Dataset Wrapper (copied from finetune_chest_mnist.py) ---
class MedMNISTDataset(Dataset):
    def __init__(self, split="test", size=64, use_labels=True, **super_kwargs):
        self._split = split
        self._size = size
        self._dataset = medmnist.ChestMNIST(split=self._split, download=True, as_rgb=True, size=self._size)
        name = f"ChestMNIST_{self._split}_{self._size}"
        raw_shape = [len(self._dataset), 3, self._size, self._size]
        super().__init__(name=name, raw_shape=raw_shape, use_labels=use_labels, **super_kwargs)

    def _load_raw_image(self, raw_idx):
        image, _ = self._dataset[raw_idx]
        image = np.array(image).transpose(2, 0, 1) # HWC -> CHW
        return image

    def _load_raw_labels(self):
        return np.zeros([len(self._dataset), 1000], dtype=np.float32)

def main():
    device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
    
    # Path to the fine-tuned model
    network_pkl = '/workspace/training-runs/chest-mnist-full/network-snapshot-epoch-020.pkl'
    if not os.path.exists(network_pkl):
        print(f"Warning: {network_pkl} not found, searching for any snapshot...")
        import glob
        snapshots = sorted(glob.glob('/workspace/training-runs/chest-mnist-full/network-snapshot-epoch-*.pkl'))
        if snapshots:
            network_pkl = snapshots[-1]
            print(f"Using {network_pkl}")
        else:
            print("No snapshots found!")
            return

    # Load the network
    print(f'Loading network from "{network_pkl}"...')
    with dnnlib.util.open_url(network_pkl) as f:
        data = pickle.load(f)
    
    # The snapshot contains the 'ema' model
    net = data['ema'].to(device).eval()
    
    # Load test dataset
    print("Loading test dataset...")
    dataset_test = MedMNISTDataset(split='test', size=64)
    test_loader = DataLoader(dataset_test, batch_size=32, shuffle=True)
    
    # Get a batch of 32 images
    images, labels = next(iter(test_loader))
    # Normalize to [-1, 1] range as done in training
    images = (images.to(device).to(torch.float32) / 127.5 - 1)
    labels = labels.to(device)
    
    # EDM noise schedule parameters
    sigma_min = 0.002
    sigma_max = 80
    rho = 7
    num_steps = 50 
    
    # Time steps
    step_indices = torch.arange(num_steps, dtype=torch.float64, device=device)
    # sigma steps from max to min
    t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho

    def get_frame(i):
        # Current noise level
        sigma = t_steps[i].to(torch.float32)
        
        # Add noise to ground truth
        noise = torch.randn_like(images) * sigma
        x_noisy = images + noise
        
        # Apply the model to get the denoised estimate (x_0)
        with torch.no_grad():
            # Broadcast sigma to batch size
            s = sigma.expand(x_noisy.shape[0])
            denoised = net(x_noisy, s, labels)
        
        # Format images for display
        def to_img(x):
            return (x * 127.5 + 128).clip(0, 255).to(torch.uint8).cpu().permute(0, 2, 3, 1).numpy()
        
        gt_np = to_img(images)
        noisy_np = to_img(x_noisy)
        denoised_np = to_img(denoised)
        
        # Grid parameters: 8 rows, 4 groups of triplets (12 columns total)
        rows_per_grid = 8
        cols_per_grid = 4
        spacing = 4 # pixels of spacing between components of a triplet
        group_spacing = 12 # pixels of spacing between triplets
        
        # Create the grid
        # Each "cell" in the grid will be a triplet (GT, Noisy, Denoised)
        combined_rows = []
        for r in range(rows_per_grid):
            combined_cols = []
            for c in range(cols_per_grid):
                idx = r * cols_per_grid + c
                # Create a triplet with spacing
                triplet = np.concatenate([
                    gt_np[idx], 
                    np.zeros((64, spacing, 3), dtype=np.uint8), # spacing
                    noisy_np[idx], 
                    np.zeros((64, spacing, 3), dtype=np.uint8), # spacing
                    denoised_np[idx]
                ], axis=1)
                
                combined_cols.append(triplet)
                if c < cols_per_grid - 1:
                    # Add grouping spacing between triplets
                    combined_cols.append(np.zeros((64, group_spacing, 3), dtype=np.uint8))
            
            rowimg = np.concatenate(combined_cols, axis=1)
            combined_rows.append(rowimg)
            if r < rows_per_grid - 1:
                # Add vertical spacing
                combined_rows.append(np.zeros((group_spacing, rowimg.shape[1], 3), dtype=np.uint8))
        
        full_grid = np.concatenate(combined_rows, axis=0)
        return full_grid

    fig, ax = plt.subplots(figsize=(18, 12)) # Larger figure
    plt.axis('off')

    frames = []
    print(f"Generating animation with {num_steps} steps...")
    
    # Add a main super title
    fig.suptitle("Ground Truth | Noisy | Denoised Estimate (x_0)\n32 Samples from ChestMNIST", 
                 fontsize=16, fontweight='bold', y=0.95)

    for i in tqdm.tqdm(range(num_steps)):
        frame = get_frame(i)
        im = ax.imshow(frame, animated=True)
        # Update specific subtitle for each frame as a regular title update
        # We use a text object for the sigma to ensure it stays in a consistent place
        txt = ax.text(0.5, 1.02, f"Diffusion Noise Level (Sigma): {t_steps[i]:.4f}", 
                      transform=ax.transAxes, color='black', fontsize=14, 
                      fontweight='bold', ha='center', va='bottom')
        frames.append([im, txt])
    
    ani = animation.ArtistAnimation(fig, frames, interval=100, blit=True, repeat_delay=1000)
    
    output_file = 'diffusion_denoiser_test.mp4'
    print(f"Saving to {output_file}...")
    ani.save(output_file, writer='ffmpeg', fps=10)
    plt.close(fig)
    print("Done!")

if __name__ == "__main__":
    main()
