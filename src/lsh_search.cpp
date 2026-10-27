#include "image_search/lsh_search.hpp"
#include <cmath>
#include <algorithm>
#include <unordered_set>

using namespace std;

namespace image_search {

    // constructor
LSHSearch::LSHSearch(int k, int L, float w, int vector_dim, int seed)
    : k_(k), L_(L), w_(w), dim_(vector_dim), table_size_(10007) 
{
    mt19937 rng(seed);
    normal_distribution<float> norm_dist(0.0f, 1.0f);
    uniform_real_distribution<float> unif_dist(0.0f, w_);
    uniform_int_distribution<int> r_dist(1, 32767);

    tables_.resize(L_);

    // initialization of L Hash Tables
    for (int l = 0; l < L_; ++l) {
        tables_[l].functions.resize(k_);
        tables_[l].r.resize(k_);

        for (int i = 0; i < k_; ++i) {
            // a_i ~ N(0, I)
            tables_[l].functions[i].a.resize(dim_);
            for (int d = 0; d < dim_; ++d) {
                tables_[l].functions[i].a[d] = norm_dist(rng);
            }
            // b_i ~ U(0, w)
            tables_[l].functions[i].b = unif_dist(rng);
            // r_i
            tables_[l].r[i] = r_dist(rng);
        }
    }
}

int LSHSearch::compute_h(const HashFunction& hf, const vector<float>& vec) const {
    float dot = 0.0f;   // dot product
    const float* pA = hf.a.data();
    const float* pV = vec.data();
    for (int d=0; d<dim_; d++) {
        dot += pA[d]*pV[d];
    }
    return static_cast<int>(floorf((dot+hf.b)/w_)); // return integer part
}

int LSHSearch::compute_g(const HashTable& table, const vector<float>& vec) const {
    long long sum=0;
    for (int i=0; i < k_; i++) {
        int h_val = compute_h(table.functions[i], vec);
        sum += static_cast<long long>(table.r[i])*h_val;
    }
    int bucket = static_cast<int>(sum % table_size_);
    if (bucket < 0) bucket += table_size_;
    return bucket;
}

void LSHSearch::build_index(const vector<ImageEntry>& database) {
    for (int l = 0; l < L_; l++) {
        tables_[l].buckets.clear();
    }

    // add every image in the L hash tables
    for (size_t idx=0; idx<database.size(); idx++) {
        for (int l=0; l<L_; l++) {
            int bucket = compute_g(tables_[l], database[idx].vec);
            tables_[l].buckets[bucket].push_back(idx);
        }
    }
}

vector<SearchResult> LSHSearch::search(
    const vector<float>& query_vec,
    const vector<ImageEntry>& database,
    size_t top_N) const 
{
    unordered_set<size_t> candidate_indices;

    // collect candidate indices from the L hash tables
    for (int l=0; l<L_; l++) {
        int bucket = compute_g(tables_[l], query_vec);
        auto it = tables_[l].buckets.find(bucket);
        if (it != tables_[l].buckets.end()) {
            for (size_t idx : it->second) {
                candidate_indices.insert(idx); // std::unordered_set filters duplicate indices
            }
        }
    }

    // compute actual distance of candidates
    vector<SearchResult> candidates_results;
    candidates_results.reserve(candidate_indices.size());

    for (size_t idx : candidate_indices) {
        const auto& entry = database[idx];
        float dist_sq = 0.0f;
        for (int d=0; d<dim_; d++) {
            float diff = query_vec[d]-entry.vec[d];
            dist_sq += diff*diff;
        }
        candidates_results.push_back({entry.id, sqrtf(dist_sq)});
    }

    // partial sort for N nearest neighbors
    size_t n = min(top_N, candidates_results.size());
    partial_sort(candidates_results.begin(), candidates_results.begin()+n, candidates_results.end(),
        [](const SearchResult& a, const SearchResult& b) {
            return a.distance < b.distance;
        });

    candidates_results.resize(n);
    return candidates_results;
}

vector<vector<SearchResult>> LSHSearch::search_all(const VectorDatabase& db, size_t top_N) const 
{
    vector<vector<SearchResult>> all_query_results;
    all_query_results.reserve(db.query_images.size());

    for (const auto& q_entry : db.query_images) {
        auto res = search(q_entry.vec, db.database_images, top_N);
        all_query_results.push_back(move(res));
    }

    return all_query_results;
}

} // namespace image_search