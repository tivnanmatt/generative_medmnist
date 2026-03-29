import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import medmnist
import numpy as np
from diffusion_models import ElucidatingDiffusionModel

# If MedMNISTDataset is not in dataset.py, let's redefine it here for convenience
def get_medmnist_class(dataset_name):
    return getattr(medmnist, dataset_name)

class MedMNISTDatasetWrapper(torch.utils.data.Dataset):
    def __init__(self, dataset_name="ChestMNIST", split="train", size=64, as_rgb=True, download=True):
        DataClass = get_medmnist_class(dataset_name)
        self.ds = DataClass(split=split, download=download, as_rgb=as_rgb, size=size)
        
    def __len__(self):
        return len(self.ds)

    def __getitem__(self, index):
        img, target = self.ds[index]
        # Convert PIL to tensor [0, 255] then handled by EDMWrapper
        img = np.array(img)
        if len(img.shape) == 2:
            img = img[np.newaxis, ...]
        else:
            img = img.transpose(2, 0, 1) # HWC -> CHW
        return torch.from_numpy(img), torch.zeros(1000) # Dummy labels for ImageNet pretrained

def finetune_medmnist(
    dataset_name="ChestMNIST",
    size=64,
    batch_size=16,
    num_epochs=10,
    lr=1e-4,
    resume_pkl=None,
    run_dir=None,
    device=torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu'),
    use_wandb=True
):
    # Determine base directory
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if run_dir is None:
        run_dir = os.path.join(base_dir, "training-runs", f"{dataset_name.lower()}-finetune")
    elif not os.path.isabs(run_dir):
        run_dir = os.path.join(base_dir, run_dir)

    # 1. Load Data
    print(f"Loading {dataset_name}...")
    DataClass = getattr(medmnist, dataset_name)
    
    train_dataset = DataClass(split="train", size=size, download=True, as_rgb=True)
    val_dataset = DataClass(split="val", size=size, download=True, as_rgb=True)

    # Wrapper to match expected format (CHW)
    def transform(img):
        img = np.array(img).transpose(2, 0, 1)
        return torch.from_numpy(img)

    class TransformedDataset(torch.utils.data.Dataset):
        def __init__(self, ds): self.ds = ds
        def __len__(self): return len(self.ds)
        def __getitem__(self, i):
            img, _ = self.ds[i]
            return transform(img), torch.zeros(1000)

    train_loader = DataLoader(TransformedDataset(train_dataset), batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(TransformedDataset(val_dataset), batch_size=batch_size, shuffle=False, num_workers=4)

    # 2. Initialize Model
    model = ElucidatingDiffusionModel(device=device)
    if resume_pkl:
        model.load_model(resume_pkl)
    else:
        # Default initialization for 64x64 if no checkpoint provided
        model.init_model(img_resolution=size, img_channels=3, label_dim=1000)

    # 3. Setup Optimizer
    optimizer = torch.optim.Adam(model.net.parameters(), lr=lr)

    # 4. Train
    model.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=num_epochs,
        optimizer=optimizer,
        run_dir=run_dir,
        use_wandb=use_wandb
    )

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="ChestMNIST")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--run_dir", type=str, default=None)
    parser.add_argument("--no_wandb", action="store_true")
    
    args = parser.parse_args()

    # Handle relative resume path
    if args.resume and not os.path.isabs(args.resume):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        args.resume = os.path.join(base_dir, args.resume)
    
    finetune_medmnist(
        dataset_name=args.dataset,
        size=args.size,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        lr=args.lr,
        resume_pkl=args.resume,
        run_dir=args.run_dir,
        use_wandb=not args.no_wandb
    )
