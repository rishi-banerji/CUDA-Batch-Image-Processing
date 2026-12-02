# CUDA-Accelerated Batch Image Processing

This CUDA C++ project applies inversion, brightness adjustment, Gaussian blur,
and Sobel edge detection to grayscale images using four custom GPU kernels.

The T4 run processed 500 synthetic 256 × 256 images in one execution and generated 2,000 output images.

- [Source code and build/run instructions](CUDA-Batch-Image-Processing/README.md)
- [GPU execution log](proof_of_execution/artifacts/execution_log.txt)
- [Verification results and sample outputs](proof_of_execution/artifacts/)
