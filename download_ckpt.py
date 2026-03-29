
import urllib.request
import os

url = "https://nvlabs-fi-cdn.nvidia.com/edm/pretrained/edm-imagenet-64x64-cond-adm.pkl"
output_path = "/workspace/generative_medmnist/checkpoints/edm-imagenet-64x64-cond-adm.pkl"

print(f"Downloading {url} to {output_path}...")
urllib.request.urlretrieve(url, output_path)
print("Download complete.")
