# CUDA-Accelerated Batch Image Processing

## Project Overview

This project demonstrates large-scale image processing using
CUDA C++ and GPU parallel computing. It processes 500 grayscale
images using four custom CUDA kernels on an NVIDIA Tesla T4 GPU.

The objective is to demonstrate GPU-based image processing,
parallel execution, CUDA memory management and performance
measurement.

## Features

- Batch processing of 500 grayscale images
- Custom CUDA kernels
- Image inversion
- Brightness adjustment
- Gaussian blur
- Sobel edge detection
- Command-line argument support
- Automated compilation using Makefile
- Automated execution using Bash
- GPU performance measurement
- CPU-based correctness verification
- Execution logs and visual results

## Technologies Used

- CUDA C++
- C++17
- Python
- NumPy
- SciPy
- Pillow
- Matplotlib
- GNU Make
- Bash
- Google Colab

## Project Structure

```text
CUDA-Batch-Image-Processing/
├── src/
│   ├── main.cu
│   └── test_gpu.cu
├── scripts/
│   └── generate_dataset.py
├── artifacts/
│   ├── gpu_info.txt
│   ├── execution_log.txt
│   ├── verification.txt
│   ├── summary.txt
│   └── sample_results/
├── Makefile
├── run.sh
├── README.md
└── .gitignore
```

The dataset and output directories are generated locally
during execution.

## Dataset

The project uses a synthetic dataset of 500 grayscale
images containing random backgrounds, rectangles and circles.

| Property | Value |
|---|---|
| Number of images | 500 |
| Image resolution | 256 x 256 |
| Image format | Binary PGM |
| Pixel intensity | 0-255 |
| Dataset disk usage | Approximately 34 MB |
| Total input pixels | 32,768,000 |

A fixed random seed is used to make dataset generation
reproducible.

## System Requirements

- NVIDIA CUDA-compatible GPU
- NVIDIA CUDA Toolkit
- C++17-compatible compiler
- Python 3
- GNU Make
- NumPy, Pillow, SciPy and Matplotlib

Install the Python dependencies if necessary:

```bash
pip install numpy pillow scipy matplotlib
```

## Dataset Generation

Generate 500 input images using:

```bash
python3 scripts/generate_dataset.py --output dataset --count 500 --width 256 --height 256
```

## Build Instructions

Compile the CUDA program:

```bash
make
```

The default compilation target is sm_75, which corresponds
to the NVIDIA Tesla T4 GPU.

To compile for another compatible GPU architecture:

```bash
make clean
make ARCH=sm_80
```

## Execution Instructions

Give execution permission to the script:

```bash
chmod +x run.sh
```

Process all 500 images using all four CUDA kernels:

```bash
bash run.sh 500 all
```

Alternatively, execute the compiled program directly:

```bash
./image_processor --input dataset --output output --operation all --count 500
```

### Individual Operations

Image inversion:

```bash
./image_processor --operation invert --count 500
```

Brightness adjustment:

```bash
./image_processor --operation brightness --brightness 50 --count 500
```

Gaussian blur:

```bash
./image_processor --operation blur --count 500
```

Sobel edge detection:

```bash
./image_processor --operation sobel --count 500
```

Display available arguments:

```bash
./image_processor --help
```

## Command-Line Arguments

| Argument | Description | Default |
|---|---|---|
| --input | Input directory | dataset |
| --output | Output directory | output |
| --operation | Image processing operation | all |
| --count | Number of input images | 500 |
| --brightness | Brightness adjustment value | 50 |
| --help | Display usage information | - |

Supported operations:

- invert
- brightness
- blur
- sobel
- all

## CUDA Implementation

The host program reads grayscale images and transfers
pixel data from CPU memory to GPU memory using cudaMemcpy.

Each CUDA thread processes one pixel independently.
The kernels use 256 threads per block.

After processing, the results are transferred back
to host memory and saved as PGM images.

Each operation is applied independently to the
original input image.

### Image Inversion

Reverses the intensity of each pixel.

Output = 255 - Input

### Brightness Adjustment

Increases or decreases pixel intensity while keeping
the result within the valid range of 0 to 255.

### Gaussian Blur

Uses a weighted 3 x 3 convolution filter to reduce
noise and smooth the input image.

The Gaussian filter is:

```text
1  2  1
2  4  2
1  2  1
```

The weighted sum is divided by 16.

### Sobel Edge Detection

Calculates horizontal and vertical intensity gradients
using two 3 x 3 Sobel filters.

The gradient magnitude is calculated and limited
to the valid grayscale intensity range.

Both convolution kernels use clamped image boundaries.

## Execution Environment

| Component | Specification |
|---|---|
| Platform | Google Colab |
| GPU | NVIDIA Tesla T4 |
| GPU Memory | 15 GB |
| CUDA Toolkit | 13.0 |
| Compute Capability | 7.5 |
| C++ Compiler | GCC 13.3.0 |
| Threads per Block | 256 |

## Actual Performance Results

The program successfully processed all 500 input images
using four CUDA kernels in a single execution.

| Performance Metric | Result |
|---|---|
| Input images processed | 500 |
| Operations per image | 4 |
| Output images generated | 2,000 |
| Total input pixels | 32,768,000 |
| Total pixel-level operations | 131,072,000 |
| Total GPU kernel time | 26.7892 ms |
| Total batch execution time | 0.4131 seconds |
| Throughput | 1210.4503 images/second |
| Execution status | SUCCESS |

## Output Verification

| Operation | Generated Images |
|---|---:|
| Image Inversion | 500 |
| Brightness Adjustment | 500 |
| Gaussian Blur | 500 |
| Sobel Edge Detection | 500 |
| Total | 2,000 |

GPU-generated inversion and brightness results were
compared against independent CPU reference calculations
for all 500 input images.

Additional verification results are available in
artifacts/verification.txt.

## Sample Results

The following comparison shows the original images
and the results of the four CUDA operations.

![CUDA Image Processing Results](artifacts/sample_results/comparison.png)

## Proof of Execution

Execution artifacts are available in the artifacts directory:

- GPU information
- Complete execution logs
- Output verification results
- Execution summary
- Before-and-after sample images

The complete execution log demonstrates that all
500 images were processed in a single program execution.

## Performance Analysis

CUDA events are used to measure GPU kernel execution time.
The C++ chrono library measures total batch execution time.

The difference between these measurements includes
image loading, memory allocation, memory transfers,
kernel synchronization and output file writing.

A separate CPU performance benchmark was not conducted.
Therefore, the measurements do not establish a numerical
CPU-to-GPU speedup.

## Limitations

- The image reader supports the binary PGM format produced
  by the dataset generator.
- Input images are processed sequentially on the host,
  while pixels are processed in parallel on the GPU.
- GPU memory is allocated separately for each input image.

## Future Improvements

- Implement CUDA streams for concurrent image processing.
- Optimize convolution using shared memory.
- Reuse allocated GPU memory.
- Add support for RGB, PNG and JPEG images.
- Compare CPU and GPU execution performance.
- Support larger datasets.

## Clean Build

Remove compiled executable files:

```bash
make clean
```

## References

- NVIDIA CUDA Documentation:
  https://docs.nvidia.com/cuda/

- CUDA C++ Programming Guide:
  https://docs.nvidia.com/cuda/cuda-c-programming-guide/

- Google C++ Style Guide:
  https://google.github.io/styleguide/cppguide.html

## Conclusion

The project demonstrates GPU-based batch image processing
using custom CUDA kernels. A total of 500 input images
were processed successfully, producing 2,000 output images
and demonstrating CUDA parallel computation at scale.
