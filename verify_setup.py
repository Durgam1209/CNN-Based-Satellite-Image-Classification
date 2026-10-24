
import sys
import torch
import torchvision
import streamlit
from PIL import Image

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("Streamlit:", streamlit.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Compute device:", "cuda" if torch.cuda.is_available() else "cpu")

x = torch.rand(3, 64, 64)
print("Test image tensor shape:", tuple(x.shape))
print("TerraVision setup verification passed!")
