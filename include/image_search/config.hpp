#pragma once

#include <string>
#include <iostream>

namespace image_search {

enum class SearchMethod {
    NONE,
    EXACT,
    LSH,
    HYPERCUBE,
    IVFFLAT,
    IVFPQ
};

struct Config {
    // common parameters
    std::string hp_path;
    std::string mir_path;
    std::string split_file;
    std::string output_file;
    std::string eval_set = "validation"; // "validation" or "test"
    
    int vocab_size = 256;  // K (number of k-means centers SIFT)
    int S = 500;           // max SIFT descriptors per train image
    int D = 1000;          // number of MIRFlickr images
    int seed = 1;          // seed for pseudonumber generator
    bool use_cache = false;

    // chosen search method
    SearchMethod method = SearchMethod::NONE;

    // LSH parameters 
    int lsh_k = 4;
    int lsh_L = 5;
    double lsh_w = 0.05;

    // Hypercube parameters
    int hypercube_kproj = 10;
    double hypercube_w = 0.05;
    int hypercube_M = 500;
    int hypercube_probes = 10;

    // IVFFlat parameters
    int ivfflat_kclusters = -1; // if = -1 : ⌈√n⌉
    int ivfflat_nprobe = 5;

    // IVFPQ parameters
    int ivfpq_kclusters = -1;  // if = -1 : ⌈√n⌉
    int ivfpq_nprobe = 5;
    int ivfpq_M = 16;
    int ivfpq_nbits = 8;

    // parsing arg function
    static Config parse_args(int argc, char* argv[]);
    void print() const;
};

} // image_search namespace