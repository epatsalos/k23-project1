#pragma once

#include <vector>
#include <string>
#include <unordered_map>
#include <random>
#include "image_search/dataset_vectorizer.hpp"
#include "image_search/exact_search.hpp"
#include "image_search/lsh_search.hpp"

namespace image_search {

class HypercubeSearch {
public:
    HypercubeSearch(int kproj, float w, int M, int probes, int vector_dim, int seed);

    // make index of Hypercube from vector database
    void build_index(const std::vector<ImageEntry>& database);

    // search top-N for one query
    std::vector<SearchResult> search(
        const std::vector<float>& query_vec,
        const std::vector<ImageEntry>& database,
        size_t top_N
    ) const;

    // search for all queries
    std::vector<std::vector<SearchResult>> search_all(
        const VectorDatabase& db,
        size_t top_N
    ) const;

private:
    int kproj_;     // d' bits (hypercube distance)
    float w_;       // window size
    int M_;         // max number of candidates
    int probes_;    // max number of probes
    int dim_;       // vectorr dimension (K)

    std::vector<HashFunction> functions_; // kproj functions h_i
    
    // f_i(h_i) -> map from integer h_i to 0 or 1 for every projection i
    mutable std::vector<std::unordered_map<int, int>> f_maps_;
    mutable std::mt19937 f_rng_;

    // mapping from vertex_key (uint64_t) -> list of images
    std::unordered_map<uint64_t, std::vector<size_t>> cube_;

    // compute h_i(x)
    int compute_h(const HashFunction& hf, const std::vector<float>& vec) const;

    // map h_i to bit {0,1}
    int get_f_bit(int proj_idx, int h_val) const;

    // compute vertex_key (d' bits)
    uint64_t compute_vertex(const std::vector<float>& vec) const;

    // get hypercube vertices sorted by Hamming distance
    std::vector<uint64_t> get_neighbor_vertices(uint64_t start_vertex) const;
};

} // namespace image_search