import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import pickle
import medmnist
from diffusion_models import ElucidatingDiffusionModel
from meanflows import EDMMeanFlowModel

def test_meanflow_predictor(
    model_path,
    dataset_name="ChestMNIST",
    size=64,
    num_test_images=4,
    noise_levels=[0.1, 0.5, 1.0],
    target_times=[0.0, 0.1, 0.5],
    output_path="outputs/meanflow_predictor_analysis.png",
    device=torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
):
    # 1. Load Model
    print(f"Loading MeanFlow model from {model_path}...")
    edm = ElucidatingDiffusionModel(device=device)
    edm.init_model(img_resolution=size, img_channels=3, label_dim=1000)
    
    with open(model_path, 'rb') as f:
        data = pickle.load(f)
    if 'net' in data:
        edm.net.load_state_dict(data['net'].state_dict())
    else:
        edm.net.load_state_dict(data.state_dict())
    edm.net.to(device).eval()
    
    from stochastic_differential_equation import OptimalTransportSDE
    sde = OptimalTransportSDE()
    pmf_model = EDMMeanFlowModel(edm, sde=sde)

    # 2. Load Real Data
    print(f"Loading {dataset_name} validation data...")
    DataClass = getattr(medmnist, dataset_name)
    ds = DataClass(split="val", size=size, download=True, as_rgb=True)
    
    imgs = []
    for i in range(num_test_images):
        img, _ = ds[i]
        img = np.array(img).transpose(2, 0, 1) # HWC -> CHW
        imgs.append(torch.from_numpy(img).float())
    imgs = torch.stack(imgs).to(device) # [B, 3, 64, 64]

    # 3. Test Predictions
    # Rows: Original, Noise Level 1 (with different r), Noise Level 2...
    num_rows = len(noise_levels) * num_test_images
    num_cols = len(target_times) + 2 # Orig, Noisy, r1, r2, r3...
    
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(num_cols*2, num_rows*2))

    for i in range(num_test_images):
        # Ensure image is moved to device and normalized to [-1, 1] for processing
        x0_raw = imgs[i:i+1].to(device).float()
        if x0_raw.max() > 1.0:
            x0 = (x0_raw / 127.5) - 1.0
        else:
            x0 = (x0_raw * 2.0) - 1.0
        
        for j, t_val in enumerate(noise_levels):
            row_idx = i * len(noise_levels) + j
            
            # Use unified SDE sampling to ensure consistency with training
            t_tensor = torch.full((1,), float(t_val), device=device)
            xt = sde.sample_x_t_given_x_0(x0, t_tensor)
            
            # Plot Original (normalized back to [0,1] for imshow)
            axes[row_idx, 0].imshow(((x0[0].cpu().numpy().transpose(1, 2, 0) + 1.0) / 2.0).clip(0, 1))
            axes[row_idx, 0].set_title(f"Orig (Img {i})")
            axes[row_idx, 0].axis('off')
            
            # Plot Noisy (x_t) - This is the forward process sample
            # Normalized for display
            xt_disp = ((xt[0].cpu().numpy().transpose(1, 2, 0) + 1.0) / 2.0).clip(0, 1)
            axes[row_idx, 1].imshow(xt_disp)
            axes[row_idx, 1].set_title(f"x_t (t={t_val:.1f})")
            axes[row_idx, 1].axis('off')
            
            # Predict for each target time r (Projections of the forward sample)
            for k, r_val in enumerate(target_times):
                with torch.no_grad():
                    # pmf_model.forward handles the math u(x_t, t, r)
                    xr_pred = pmf_model.forward(xt, t_val, r_val)
                
                # Normalize result back for visualization
                xr_disp = ((xr_pred[0].cpu().numpy().transpose(1, 2, 0) + 1.0) / 2.0).clip(0, 1)
                axes[row_idx, k+2].imshow(xr_disp)
                axes[row_idx, k+2].set_title(f"pred r={r_val:.1f}")
                axes[row_idx, k+2].axis('off')

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path)
    print(f"Analysis saved to {output_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="ChestMNIST")
    parser.add_argument("--output", type=str, default="outputs/meanflow_predictor_analysis.png")
    
    args = parser.parse_args()

    test_meanflow_predictor(
        model_path=args.model_path,
        dataset_name=args.dataset,
        output_path=args.output
    )
