#include "image_search/ivfflat_search.hpp"
#include <cmath>
#include <algorithm>
#include <limits>

using namespace std;

namespace image_search {

// constructor
IVFFlatSearch::IVFFlatSearch(int kclusters, int nprobe, int vector_dim, int seed)
    : kclusters_(kclusters), nprobe_(nprobe), dim_(vector_dim), seed_(seed) {}


/*
    partition the continuous R^K space into Voronoi cells
    and build an Inverted File (IVF) index for coarse-grained filtering
*/ 

void IVFFlatSearch::build_index(const vector<ImageEntry>& database) {
    if (database.empty()) return;

    int num_total = database.size();

    mt19937 rng(seed_);

    // sample sqrt(N) vectors for training coarse k-means centroids
    int num_samples = static_cast<int>(sqrt(num_total));
    if (num_samples < 1) num_samples = 1;

    vector<size_t> sample_indices(num_total);
    for (size_t i=0; i<(size_t)num_total; i++) sample_indices[i] = i;
    shuffle(sample_indices.begin(), sample_indices.end(), rng);

    vector<ImageEntry> train_samples;
    train_samples.reserve(num_samples);
    for (int i = 0; i < num_samples; i++) {
        train_samples.push_back(database[sample_indices[i]]);
    }

    int actual_k = min(kclusters_, num_samples);    // if database has less than requested clusters
    kclusters_ = actual_k;
    
    // k-means++ Initialization for coarse centroids
    centroids_.clear();
    centroids_.reserve(kclusters_);

    // pick first centroid randomly
    uniform_int_distribution<int> dist(0, num_samples-1);
    centroids_.push_back(train_samples[dist(rng)].vec);

    // distance tracking array, stores D(x)^2
    vector<float> min_dists(num_samples, numeric_limits<float>::max());

    while ((int)centroids_.size() < kclusters_) {
        const auto& latest_centroid = centroids_.back();
        float total_weight = 0.0f;

        for (int i=0; i<num_samples; i++) {
            float dist_sq = 0.0f;
            for (int d=0; d<dim_; d++) {
                float diff = train_samples[i].vec[d]-latest_centroid[d];
                dist_sq += diff*diff;
            }
            if (dist_sq < min_dists[i]) 
                min_dists[i] = dist_sq;

            total_weight += min_dists[i];
        }

        uniform_real_distribution<float> prob_dist(0.0f, total_weight);
        float target = prob_dist(rng);
        float current_sum = 0.0f;
        int chosen_idx = 0;

        for (int i=0; i<num_samples; i++) {
            current_sum += min_dists[i];
            if (current_sum >= target) {
                chosen_idx=i;
                break;
            }
        }
        centroids_.push_back(train_samples[chosen_idx].vec);
    }

    // Lloyd's k-means iterations (10 iterations)
    vector<int> assignments(num_samples, 0);

    for (int iter=0; iter<10; iter++) {
        // Assignment Step
        // assigns each database vector to its nearest centroid
        for (int i=0; i<num_samples; i++) {
            float min_d = numeric_limits<float>::max();
            int best_c = 0;
            for (int c=0; c<kclusters_; c++) {
                float d_sq = 0.0f;
                for (int d=0; d<dim_; d++) {
                    float diff = train_samples[i].vec[d]-centroids_[c][d];
                    d_sq += diff*diff;
                }
                if (d_sq < min_d) {
                    min_d = d_sq;
                    best_c = c;
                }
            }
            assignments[i] = best_c;
        }

        // Update Step 
        // accumulates the vector sums and element counts for each cluster then computes the new mean
        vector<vector<float>> new_centroids(kclusters_, vector<float>(dim_, 0.0f));
        vector<int> counts(kclusters_, 0);

        for (int i=0; i<num_samples; i++) {
            int c = assignments[i];
            counts[c]++;
            for (int d=0; d<dim_; d++) {
                new_centroids[c][d] += train_samples[i].vec[d];
            }
        }

        for (int c=0; c<kclusters_; c++) {
            if (counts[c] > 0) {
                for (int d=0; d<dim_; d++) {
                    centroids_[c][d] = new_centroids[c][d]/counts[c];
                }
            }
        }
    }

    // Populate Inverted Lists

    // assign() to clear any previous state and resize the outer vector to kclusters_
    inverted_lists_.assign(kclusters_, vector<size_t>());

    for (int i=0; i<num_total; i++) {
        float min_d = numeric_limits<float>::max();
        int best_c=0;
        for (int c=0; c<kclusters_; c++) {
            float d_sq = 0.0f;
            for (int d=0; d<dim_; d++) {
                float diff = database[i].vec[d]-centroids_[c][d];
                d_sq += diff*diff;
            }
            if (d_sq < min_d) {
                min_d = d_sq;
                best_c = c;
            }
        }
        inverted_lists_[best_c].push_back(i);
    }
}

vector<SearchResult> IVFFlatSearch::search(
    const vector<float>& query_vec,
    const vector<ImageEntry>& database,
    size_t top_N) const 
{
    // find query distances from all coarse centroids

    // compute squared distance between query_vec and all K centroids
    vector<pair<float, int>> centroid_dists; 
    centroid_dists.reserve(kclusters_);

    for (int c=0; c<kclusters_; c++) {
        float d_sq = 0.0f;
        for (int d=0; d<dim_; d++) {
            float diff = query_vec[d]-centroids_[c][d];
            d_sq += diff*diff;
        }
        centroid_dists.push_back({d_sq, c});
    }

    // sort centroids to find the closests nprobe
    int actual_nprobe = min(nprobe_, kclusters_);
    partial_sort(centroid_dists.begin(), centroid_dists.begin() + actual_nprobe, centroid_dists.end(),
        [](const pair<float, int>& a, const pair<float, int>& b) {
            return a.first < b.first;
        });

    // get candidates from nprobe inverted lists
    vector<SearchResult> candidates_results;

    for (int i=0; i<actual_nprobe; i++) {
        int c_idx = centroid_dists[i].second;
        for (size_t db_idx : inverted_lists_[c_idx]) {
            const auto& entry = database[db_idx];
            float dist_sq = 0.0f;
            for (int d=0; d<dim_; d++) {
                float diff = query_vec[d]-entry.vec[d];
                dist_sq += diff*diff;
            }
            candidates_results.push_back({entry.id, sqrtf(dist_sq)});
        }
    }

    // partial sort for Top-N
    size_t n = min(top_N, candidates_results.size());
    partial_sort(candidates_results.begin(), candidates_results.begin() + n, candidates_results.end(),
        [](const SearchResult& a, const SearchResult& b) {
            return a.distance < b.distance;
        });

    candidates_results.resize(n);
    return candidates_results;
}

vector<vector<SearchResult>> IVFFlatSearch::search_all(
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