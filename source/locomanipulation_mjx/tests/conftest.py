"""The tests run on the CPU: JAX would otherwise take most of the GPU's memory from whatever is using it."""
import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
