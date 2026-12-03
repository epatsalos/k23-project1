# Project 1 & 2: Image Search with Vector Representations & Geometric Verification

## Description
Content-Based Image Retrieval system using SIFT descriptors, Visual Vocabulary (k-means), Exact/Approximate Search methods (LSH, Hypercube, IVFFlat, IVFPQ), and Geometric Verification & Re-ranking (SIFT descriptor matching with Lowe's ratio test, Normalized DLT, and RANSAC homography estimation).

## Modules Implemented
- **`Config`**: Command-line argument parser for dataset paths, execution flags, method-specific hyperparameters, and geometric verification parameters (`-C`, `-rho`, `-tau`, `-T`, `-p`, `-adaptive`).
- **`SplitReader`**: Parser for `split.txt`, categorizing HPatches sequences into `train` (70), `validation` (23), and `test` (23) sets.
- **`SIFTExtractor`**: Interface using OpenCV (`cv::SIFT`) for image I/O and SIFT keypoint/descriptor extraction.
- **`VocabularyManager`**: 
  - Random sampling of up to `S` SIFT descriptors per training image.
  - Custom **k-means++** initialization algorithm.
  - Custom **Lloyd's algorithm** implementation for $k$-means clustering to form $K$ visual words $c_1, \dots, c_K \in \mathbb{R}^{128}$.
  - Image vector quantization ($x_I \in \mathbb{R}^K$) using visual word frequency histograms.
- **`DatasetVectorizer`**: Construction of vector database ($x_I \in \mathbb{R}^K$) and raw SIFT keypoint/descriptor storage for HPatches evaluation splits and MIRFlickr distractors, with binary serialization (`save_to_cache` / `load_from_cache` and `save_geo_cache` / `load_geo_cache`).
- **`ExactSearch`**: Brute-force Exact k-NN search using Euclidean distance as the baseline.
- **`LSHSearch`**: Locality-Sensitive Hashing (LSH) for $L_2$ Euclidean distance using $L$ hash tables, $k$ projections $h_i(x) = \lfloor (a_i \cdot x + b_i) / w \rfloor$.
- **`HypercubeSearch`**: Random Projection Hypercube mapping vectors to $\{0,1\}^{d'}$ vertices using $f_i(h_i) \in \{0, 1\}$ bit maps, Hamming-distance vertex traversal, candidate thresholds $M$, max probe limits (`probes`), and Top-$N$ partial sorting.
- **`IVFFlatSearch`**: Inverted File Index dividing space into coarse Voronoi clusters (k-means++ and Lloyd's), storing vectors in inverted lists, querying `nprobe` closest clusters, and evaluating candidate distances.
- **`IVFPQSearch`**: Combining coarse clustering ($\sqrt{N}$ sample) with Product Quantization on residual vectors. Sub-divides space into M sub-vectors, quantizes sub-spaces using $2^{\text{nbits}}$ centroids (1-byte codes), and evaluates distances using fast Asymmetric Distance Computation (ADC) with Look-Up Tables (LUT).
- **`SIFTMatcher`**: Exhaustive brute-force $L_2$ matching between query and candidate SIFT descriptors with Lowe's ratio test ($d_1 < \rho \cdot d_2$) using squared Euclidean distances.
- **`HomographyEstimator`**:
  - Coordinate normalization ($T, T'$ centering point centroids at $(0,0)$ and scaling average distance to $\sqrt{2}$).  - **Normalized Direct Linear Transformation (DLT)** solving $Ah = 0$ via Jacobi SVD (`Eigen3`) to estimate the $3 \times 3$ projective homography $H = T'^{-1} \tilde{H} T$.
  - Degenerate sample rejection, forward pixel reprojection error evaluation, and 4-corner transformation error computation against HPatches ground-truth matrices (`H_1_j`).
- **`RANSAC`**: Homography estimation from 4-point minimal samples with inlier threshold $\tau$, maximum trials $T_{\max}$, confidence $p$, optional adaptive iteration stopping ($N = \log(1-p)/\log(1-w^4)$), and least-squares Normalized DLT refitting over all consensus inliers.
- **`verify_main.cpp`**: Geometric verification and re-ranking pipeline retrieving top-$C$ candidates, estimating homographies, re-ranking candidates (valid homographies $\ge 10$ inliers first, ordered by descending inliers, ascending median reprojection error, and original initial rank), and evaluating `Before/After Recall@5`, `Recall@10`, `mAP@10`, `ValidHomographyRate`, `AccurateHomographyRate5px`, `MeanCornerErrorPx`, and query execution times.

## Design & Architecture Choices
- **OpenCV & Eigen3**: OpenCV (`cv::Mat`) is restricted to `SIFTExtractor`. Extracted descriptors are converted to `std::vector<std::vector<float>>` to have no dependency on OpenCV matrix headers in core algorithms, while `Eigen3` is used for Normalized DLT SVD and homography matrix operations.
- **Custom Algorithms**: All clustering (k-means++, Lloyd's), distance metrics, histograms, SIFT matching, Normalized DLT, and RANSAC loops are implemented from scratch without using OpenCV helper functions.
- **Reproducibility & Single-Threaded Execution**: Strictly single-threaded execution with deterministic `std::mt19937` seeding (`-seed` and per-query `seed + q`) for reproducible experimental execution.
- **Efficiency**: Uses squared Euclidean distances to avoid `std::sqrt` calls during k-means assignment and SIFT matching loops, compiled with `-O3` optimizations.
- **Binary Caching (`-cache`)**: Binary serialization of visual vocabulary, vector databases (`cache/db_*.bin`), and combined BoVW + SIFT keypoint/descriptor databases (`cache/db_geo_*.bin`). Parameter combinations (`eval_set`, `K`, `S`, `D`, `seed`) are encoded into the cache filename for quicker parameter-safe loading during repeated experiments.

## Precomputed Cache
To avoid recomputing SIFT keypoints and descriptors from scratch when running with `-cache`, download the precomputed cache archive (`cache.tar`, ~2.8 GB) from Google Drive and extract in the project root directory:

- **Download Link**: `https://drive.google.com/file/d/1Ocg4ikDVlX8VtbMht2nI_9sEQVN81M8V/view?usp=sharing`

```bash
tar -xf cache.tar
```

## Build Instructions for Project 1
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Usage Example Instructions
Exact Search
```bash
./build/search-hp -hp hpatches -mir mirflickr -split split.txt -vocab 256 -S 500 -D 10000 -set validation -o output.txt -seed 1
```
LSH
```bash
./build/search-hp -hp hpatches -mir mirflickr -split split.txt -vocab 16 -S 50 -D 100 -set validation -o output.txt -seed 1 -cache -lsh -k 4 -L 5 -w 1.0
```
Hypercube
```bash
./build/search-hp -hp hpatches -mir mirflickr -split split.txt -vocab 16 -S 50 -D 100 -set validation -o output.txt -seed 1 -cache -hypercube -kproj 14 -w 1.0 -M 1000 -probes 50
```
IVFFlat
```bash
./build/search-hp -hp hpatches -mir mirflickr -split split.txt -vocab 16 -S 50 -D 100 -set validation -o output.txt -seed 1 -cache -ivfflat -kclusters 5 -nprobe 2
```
IVFPQ
```bash
./build/search-hp -hp hpatches -mir mirflickr -split split.txt -vocab 16 -S 50 -D 100 -set validation -o output.txt -seed 1 -cache -ivfpq -kclusters 5 -nprobe 2 -M 4 -nbits 8
```

## Build Instructions for Project 2
Exact Search + Geometric Verification
```bash
./build/verify -hp hpatches -mir mirflickr -split split.txt -vocab 256 -S 500 -D 10000 -set test -exact -C 50 -rho 0.72 -tau 3.0 -T 2000 -p 0.99 -adaptive 0 -seed 1 -cache -o output.txt
```
LSH + Geometric Verification
```bash
./build/verify -hp hpatches -mir mirflickr -split split.txt -vocab 256 -S 500 -D 10000 -set test -lsh -k 4 -L 5 -w 4.0 -C 50 -rho 0.72 -tau 3.0 -T 2000 -p 0.99 -adaptive 0 -seed 1 -cache -o output.txt
```
Hypercube + Geometric Verification
```bash
./build/verify -hp hpatches -mir mirflickr -split split.txt -vocab 256 -S 500 -D 10000 -set test -hypercube -kproj 14 -w 4.0 -M 100 -probes 10 -C 50 -rho 0.72 -tau 3.0 -T 2000 -p 0.99 -adaptive 0 -seed 1 -cache -o output.txt
```
IVFFlat + Geometric Verification
```bash
./build/verify -hp hpatches -mir mirflickr -split split.txt -vocab 256 -S 500 -D 10000 -set test -ivfflat -kclusters 16 -nprobe 5 -C 50 -rho 0.72 -tau 3.0 -T 2000 -p 0.99 -adaptive 0 -seed 1 -cache -o output.txt
```
IVFPQ + Geometric Verification
```bash
./build/verify -hp hpatches -mir mirflickr -split split.txt -vocab 256 -S 500 -D 10000 -set test -ivfpq -kclusters 16 -nprobe 5 -M 16 -nbits 4 -C 50 -rho 0.72 -tau 3.0 -T 2000 -p 0.99 -adaptive 0 -seed 1 -cache -o output.txt
```
