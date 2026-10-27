#pragma once

#include <vector>
#include <string>
#include <unordered_map>
#include <random>
#include "image_search/dataset_vectorizer.hpp"
#include "image_search/exact_search.hpp"
#include "image_search/config.hpp"

namespace image_search {

// hash function : hash h_i(x) = floor((a*x+b)/w)
struct HashFunction {
    std::vector<float> a; // vector from N(0,1)
    float b;              // value from U(0, w)
};

// Δομή για ένα Hash Table
struct HashTable {
    // Mapping from bucket_index -> list of indices of images from dataset
    std::unordered_map<int, std::vector<size_t>> buckets;
    std::vector<HashFunction> functions; // k hash functions
    std::vector<int> r;                  // k random integers r_i
};

class LSHSearch {
public:
    LSHSearch(int k, int L, float w, int vector_dim, int seed);

    // make L Hash Tables from vector dataset
    void build_index(const std::vector<ImageEntry>& database);

    // search N nearest neighbors for a query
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
    int k_;
    int L_;
    float w_;
    int dim_;
    int table_size_;
    std::vector<HashTable> tables_;

    // compute h_i(x)
    int compute_h(const HashFunction& hf, const std::vector<float>& vec) const;

    // compute bucket_index g(x) for a specific hash table
    int compute_g(const HashTable& table, const std::vector<float>& vec) const;
};

} // namespace image_search