import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import pickle
from diffusion_models import ElucidatingDiffusionModel
from meanflows import EDMMeanFlowModel
from samplers import MeanFlowSampler

def test_unconditional_meanflow(
    model_path,
    num_samples=16,
    num_steps=1,
    img_resolution=64,
    img_channels=3,
    output_path="outputs/unconditional_meanflow_test.png",
    device=torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
):
    # 1. Load the model
    print(f"Loading MeanFlow model from {model_path}...")
    edm = ElucidatingDiffusionModel(device=device)
    
    # We need to initialize the architecture before loading snapshots
    edm.init_model(img_resolution=img_resolution, img_channels=img_channels, label_dim=1000)
    
    # Note: our snapshots were saved using pickle.dump
    with open(model_path, 'rb') as f:
        data = pickle.load(f)
        
    if 'net' in data:
        edm.net.load_state_dict(data['net'].state_dict())
    else:
        edm.net.load_state_dict(data.state_dict())
    
    edm.net.to(device)
    
    pmf_model = EDMMeanFlowModel(edm)
    sampler = MeanFlowSampler(pmf_model)

    # 2. Sample from noise x_T ~ N(0, I)
    # Using OT process: x_1 = eps
    x_T = torch.randn((num_samples, img_channels, img_resolution, img_resolution), device=device)
    
    print(f"Sampling with {num_steps} MeanFlow steps...")
    with torch.no_grad():
        x_0_gen = sampler.sample(x_T, t_start=1.0, num_steps=num_steps)

    # 3. Post-process and save
    x_0_gen = x_0_gen.cpu().numpy().transpose(0, 2, 3, 1)
    # Clip to [0, 255] and convert to uint8
    x_0_gen = np.clip(x_0_gen, 0, 255).astype(np.uint8)

    # Plot as grid
    grid_size = int(np.sqrt(num_samples))
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(10, 10))
    for i in range(num_samples):
        ax = axes[i // grid_size, i % grid_size]
        ax.imshow(x_0_gen[i])
        ax.axis('off')
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path)
    print(f"Saved results to {output_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    # Handle the case where the script is run from the project root or the current directory
    default_model = "generative_medmnist/training-runs/chest-mnist-meanflow-restarted-baseline/pmf-network-epoch-009.pkl"
    if not os.path.exists(default_model):
        default_model = "training-runs/chest-mnist-meanflow-restarted-baseline/pmf-network-epoch-009.pkl"
        
    parser.add_argument("--model_path", type=str, default=default_model)
    parser.add_argument("--num_samples", type=int, default=16)
    parser.add_argument("--num_steps", type=int, default=1)
    parser.add_argument("--output", type=str, default="outputs/unconditional_meanflow_test.png")
    
    args = parser.parse_args()

    test_unconditional_meanflow(
        model_path=args.model_path,
        num_samples=args.num_samples,
        num_steps=args.num_steps,
        output_path=args.output
    )
