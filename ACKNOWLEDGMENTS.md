# Libraries and model components

MVSEG uses the following libraries:

- PyTorch and torchvision for model training and image transforms.
- NumPy and SciPy for numerical operations.
- Pillow and OpenCV for image loading and processing.
- scikit-image for Felzenszwalb segmentation.
- CuPy for connected-component labeling on the GPU.
- matplotlib for plotting.

The model combines a ResNeXt-101 32x4d backbone, ASPP feature extraction, CBAM channel attention, and region-based cross-attention.
