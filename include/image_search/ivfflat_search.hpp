#pragma once

#include <vector>
#include <string>
#include <random>
#include "image_search/dataset_vectorizer.hpp"
#include "image_search/exact_search.hpp"

namespace image_search {

class IVFFlatSearch {
private:
    int kclusters_; // number of coarse centroids 
    int nprobe_;    // number of closest Inverted lists
    int dim_;
    int seed_;

    std::vector<std::vector<float>> centroids_;            // kclusters x dim (centers of Voronoi cells)
    std::vector<std::vector<size_t>> inverted_lists_;     // kclusters lists from indices

public:
    IVFFlatSearch(int kclusters, int nprobe, int vector_dim, int seed);

    // train coarse centroids and create Inverted Index
    void build_index(const std::vector<ImageEntry>& database);

    // search Top-N for one query
    std::vector<SearchResult> search(
        const std::vector<float>& query_vec,
        const std::vector<ImageEntry>& database,
        size_t top_N
    ) const;

    // search for all queries
    std::vector<std::vector<SearchResult>> search_all(const VectorDatabase& db, size_t top_N) const;
};

} // namespace image_search