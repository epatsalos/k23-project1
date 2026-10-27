# Project 1: Image Search with Vector Representations

## Description
Content-Based Image Retrieval system using SIFT descriptors, Visual Vocabulary (k-means), and Exact/Approximate Search methods (LSH, Hypercube, IVFFlat, IVFPQ).


## Modules Implemented So Far
- **`Config`**: Command-line argument parser for dataset paths, execution flags, and method-specific hyperparameters.
- **`SplitReader`**: Parser for `split.txt`, categorizing HPatches sequences into `train` (70), `validation` (23), and `test` (23) sets.
- **`SIFTExtractor`**: Interface using OpenCV (`cv::SIFT`) for image I/O and SIFT descriptor extraction.
- **`VocabularyManager`**: 
  * Random sampling of up to `S` SIFT descriptors per training image.
  * Custom **k-means++** initialization algorithm.
  * Custom **Lloyd's algorithm** implementation for $k$-means clustering to form $K$ visual words $c_1, \dots, c_K \in \mathbb{R}^{128}$.
  * Image vector quantization ($x_I \in \mathbb{R}^K$) using visual word frequency histograms.
- **`DatasetVectorizer`**: Construction of vector database ($x_I \in \mathbb{R}^K$) for HPatches evaluation splits and MIRFlickr distractors.
- **`ExactSearch`**: Brute-force Exact k-NN search using Euclidean distance as the baseline.
- **`LSHSearch`**: Locality-Sensitive Hashing (LSH) for $L_2$ Euclidean distance using $L$ hash tables, $k$ projections $h_i(x) = \lfloor (a_i \cdot x + b_i) / w \rfloor$

## Design & Architecture Choices
- **OpenCV**: OpenCV (`cv::Mat`) is restricted to `SIFTExtractor`. Extracted descriptors are converted to `std::vector<std::vector<float>>` to have no dependency on external matrix headers in core algorithms.
- **Custom Algorithms**: All clustering (k-means++, Lloyd's), distance metrics, and histograms are implemented from scratch without using OpenCV helper functions.
- **Reproducibility**: Pseudorandom sampling uses `std::mt19937` with configurable seeding (`-seed`) for deterministic experimental execution.
- **Efficiency**: Uses squared Euclidean distances to avoid `std::sqrt` calls during k-means assignment loops, compiled with `-O3` optimizations.
- **Binary Caching (`-cache`)**: Binary serialization of  visual vocabulary and vector database. Parameter combinations (`split`, `K`, `S`, `D`, `seed`, `eval_set`) are encoded into the cache filename for quicker parameter-safe loading during repeated experiments.


## Build Instructions
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Usage Example Instructions
```bash
./build/search-hp -hp hpatches -mir mirflickr -split split.txt -vocab 256 -S 500 -D 10000 -set validation -o output.txt -seed 1
```
