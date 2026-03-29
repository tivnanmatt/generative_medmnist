import torch
import medmnist

    # from medmnist.dataset import (PathMNIST, ChestMNIST, DermaMNIST, OCTMNIST, PneumoniaMNIST, RetinaMNIST,
    #                               BreastMNIST, BloodMNIST, TissueMNIST, OrganAMNIST, OrganCMNIST, OrganSMNIST,
    #                               OrganMNIST3D, NoduleMNIST3D, AdrenalMNIST3D, FractureMNIST3D, VesselMNIST3D, SynapseMNIST3D)
    # from medmnist.evaluator import Evaluator

# class MedMNIST(Dataset):
#     flag = ...

#     def __init__(
#         self,
#         split,
#         transform=None,
#         target_transform=None,
#         download=False,
#         as_rgb=False,
#         root=DEFAULT_ROOT,
#         size=None,
#         mmap_mode=None,
#     ):
#         """
#         Args:

#             split (string): 'train', 'val' or 'test', required
#             transform (callable, optional): A function/transform that takes in an PIL image and returns a transformed version. Default: None.
#             target_transform (callable, optional): A function/transform that takes in the target and transforms it. Default: None.
#             download (bool, optional): If true, downloads the dataset from the internet and puts it in root directory. If dataset is already downloaded, it is not downloaded again. Default: False.
#             as_rgb (bool, optional): If true, convert grayscale images to 3-channel images. Default: False.
#             size (int, optional): The size of the returned images. If None, use MNIST-like 28. Default: None.
#             mmap_mode (str, optional): If not None, read image arrays from the disk directly. This is useful to set `mmap_mode='r'` to save memory usage when the dataset is large (e.g., PathMNIST-224). Default: None.
#             root (string, optional): Root directory of dataset. Default: `~/.medmnist`.

#         """



SIZE=64


dataset_train = medmnist.ChestMNIST(split="train", download=True, as_rgb=True, size=SIZE)
dataset_val = medmnist.ChestMNIST(split="val", download=True, as_rgb=True, size=SIZE)
dataset_test = medmnist.ChestMNIST(split="test", download=True, as_rgb=True, size=SIZE)

dataloader_train = torch.utils.data.DataLoader(dataset_train, batch_size=128, shuffle=True)
dataloader_val = torch.utils.data.DataLoader(dataset_val, batch_size=128, shuffle=False)
dataloader_test = torch.utils.data.DataLoader(dataset_test, batch_size=128, shuffle=False)

print(dataset_train[0])
print(dataset_train.info)
print(dataset_train)