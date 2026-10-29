#pragma once

#include <vector>
#include <string>
#include <cstdint>
#include <random>
#include "image_search/dataset_vectorizer.hpp"
#include "image_search/exact_search.hpp"

namespace image_search {

// structure to Inverted List for IVFPQ
struct PQEntry {
    size_t db_idx;                 // image index in database
    std::vector<uint8_t> pq_code;  // M bytes (uint8_t -> [0, 255])
};

class IVFPQSearch {
private:
    int kclusters_;
    int nprobe_;
    int M_;         // number of sub-vectors 
    int k_sub_;     // number of sub-centroids
    int dim_;       // dimension K
    int d_sub_;     // K/M
    int seed_;

    std::vector<std::vector<float>> coarse_centroids_; // kclusters x dim
    // codebooks_[m][c_sub] -> sub-centroid dimension d_sub_
    std::vector<std::vector<std::vector<float>>> codebooks_; 
    std::vector<std::vector<PQEntry>> inverted_lists_;  // Inverted Lists with PQ codes


public:
    IVFPQSearch(int kclusters, int nprobe, int M, int k_sub, int vector_dim, int seed);

    // make IVFPQ index
    void build_index(const std::vector<ImageEntry>& database);

    // search Top-N for one query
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

};

} // namespace image_search