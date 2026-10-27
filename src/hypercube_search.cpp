#include "image_search/hypercube_search.hpp"
#include <cmath>
#include <algorithm>
#include <unordered_set>

using namespace std;

namespace image_search {

// constructor
HypercubeSearch::HypercubeSearch(int kproj, float w, int M, int probes, int vector_dim, int seed)
    : kproj_(kproj), w_(w), M_(M), probes_(probes), dim_(vector_dim), f_rng_(seed)
{
    mt19937 rng(seed);
    normal_distribution<float> norm_dist(0.0f, 1.0f);
    uniform_real_distribution<float> unif_dist(0.0f, w_);

    functions_.resize(kproj_);
    f_maps_.resize(kproj_);

    for (int i = 0; i < kproj_; ++i) {
        functions_[i].a.resize(dim_);
        for (int d = 0; d < dim_; ++d) {
            functions_[i].a[d] = norm_dist(rng);
        }
        functions_[i].b = unif_dist(rng);
    }
}

int HypercubeSearch::compute_h(const HashFunction& hf, const vector<float>& vec) const {
    float dot = 0.0f;
    const float* pA = hf.a.data();
    const float* pV = vec.data();
    for (int d = 0; d < dim_; ++d) {
        dot += pA[d] * pV[d];
    }
    return static_cast<int>(floorf((dot + hf.b) / w_));
}

// get f_i (h_i)
int HypercubeSearch::get_f_bit(int proj_idx, int h_val) const {
    auto& map = f_maps_[proj_idx];
    auto it = map.find(h_val);
    if (it != map.end()) {
        return it->second;
    }
    // get random 0 or 1 and save in map if h_i is new
    int bit = f_rng_()%2;
    map[h_val] = bit;
    return bit;
}

// compute vertex (uint64 bitstring)
uint64_t HypercubeSearch::compute_vertex(const vector<float>& vec) const {
    uint64_t vertex=0;
    for (int i=0; i < kproj_; i++) {
        int h_val = compute_h(functions_[i], vec);
        int bit = get_f_bit(i, h_val);
        if (bit) {
            vertex |= (1ULL << i);
        }
    }
    return vertex;
}

void HypercubeSearch::build_index(const vector<ImageEntry>& database) {
    cube_.clear();
    for (size_t idx=0; idx < database.size(); idx++) {
        uint64_t vertex = compute_vertex(database[idx].vec);
        cube_[vertex].push_back(idx);
    }
}

// get Hypercube vertices sorted based on Hamming distance
vector<uint64_t> HypercubeSearch::get_neighbor_vertices(uint64_t start_vertex) const {
    vector<pair<int, uint64_t>> vertices_with_dist;
    uint64_t max_num_vertices = 1ULL << kproj_; // 2^d'

    for (uint64_t v=0; v < max_num_vertices; v++) {
        uint64_t diff = start_vertex ^ v;
        int hamming_dist = 0;
        while (diff > 0) {
            hamming_dist += (diff & 1);   // checks if last bit is 1
            diff >>= 1;                   // and adds 1 to the distance
        }
        vertices_with_dist.push_back({hamming_dist, v});
    }

    sort(vertices_with_dist.begin(), vertices_with_dist.end(),
        [](const pair<int, uint64_t>& a, const pair<int, uint64_t>& b) {
            return a.first < b.first;
        });

    vector<uint64_t> sorted_vertices;
    sorted_vertices.reserve(vertices_with_dist.size()); 
    for (const auto& item : vertices_with_dist) {
        sorted_vertices.push_back(item.second);
    }

    return sorted_vertices;
}

vector<SearchResult> HypercubeSearch::search(
    const vector<float>& query_vec,
    const vector<ImageEntry>& database,
    size_t top_N) const 
{
    uint64_t query_vertex = compute_vertex(query_vec);
    vector<uint64_t> target_vertices = get_neighbor_vertices(query_vertex);

    unordered_set<size_t> candidate_indices;
    int checked_probes = 0;

     
    for (uint64_t v : target_vertices) {
        // check in unordered_map if vertex v has images of base
        auto it = cube_.find(v);
        if (it != cube_.end()) {
            checked_probes++;
            for (size_t idx : it->second) {
                candidate_indices.insert(idx);
                if ((int)candidate_indices.size() >= M_) break;
            }
        }
        if (checked_probes >= probes_ || (int)candidate_indices.size() >= M_) break;
    }

    vector<SearchResult> candidates_results;
    candidates_results.reserve(candidate_indices.size());

    // compute euclidian distance L2
    for (size_t idx : candidate_indices) {
        const auto& entry = database[idx];
        float dist_sq = 0.0f;
        for (int d = 0; d < dim_; ++d) {
            float diff = query_vec[d] - entry.vec[d];
            dist_sq += diff * diff;
        }
        candidates_results.push_back({entry.id, sqrtf(dist_sq)});
    }

    // sort only first N elements instead of all the elements
    size_t n = min(top_N, candidates_results.size());
    partial_sort(candidates_results.begin(), candidates_results.begin() + n, candidates_results.end(),
        [](const SearchResult& a, const SearchResult& b) {
            return a.distance < b.distance;
        });

    candidates_results.resize(n);
    return candidates_results;
}

vector<vector<SearchResult>> HypercubeSearch::search_all(
    const VectorDatabase& db,
    size_t top_N) const 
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