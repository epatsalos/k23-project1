#include "image_search/ivfpq_search.hpp"
#include <cmath>
#include <algorithm>
#include <limits>

using namespace std;

namespace image_search {

// constructor
IVFPQSearch::IVFPQSearch(int kclusters, int nprobe, int M, int k_sub, int vector_dim, int seed)
    : kclusters_(kclusters), nprobe_(nprobe), M_(M), k_sub_(k_sub), 
      dim_(vector_dim), d_sub_(vector_dim / M), seed_(seed) {}

void IVFPQSearch::build_index(const vector<ImageEntry>& database) {
    if (database.empty()) return;

    int num_total = database.size();
    mt19937 rng(seed_);

    // sample sqrt(N) vectors for training coarse k-means centroids
    int num_samples = static_cast<int>(sqrt(num_total));
    if (num_samples < 1) num_samples = 1;

    vector<size_t> sample_indices(num_total);
    for (size_t i=0; i < (size_t)num_total; i++) sample_indices[i] = i;
    shuffle(sample_indices.begin(), sample_indices.end(), rng);

    vector<ImageEntry> train_samples;
    train_samples.reserve(num_samples);
    for (int i = 0; i < num_samples; i++) {
        train_samples.push_back(database[sample_indices[i]]);
    }

    int actual_k = min(kclusters_, num_samples);    // if database has less than requested clusters
    kclusters_ = actual_k;

    // coarse k-means++ Initialization
    coarse_centroids_.clear();
    coarse_centroids_.reserve(kclusters_);

    uniform_int_distribution<int> dist(0, num_samples - 1);
    coarse_centroids_.push_back(train_samples[dist(rng)].vec);

    vector<float> min_dists(num_samples, numeric_limits<float>::max());

    while ((int)coarse_centroids_.size() < kclusters_) {
        const auto& latest_centroid = coarse_centroids_.back();
        float total_weight = 0.0f;

        for (int i = 0; i < num_samples; i++) {
            float dist_sq = 0.0f;
            for (int d = 0; d < dim_; d++) {
                float diff = train_samples[i].vec[d] - latest_centroid[d];
                dist_sq += diff * diff;
            }
            if (dist_sq < min_dists[i]) min_dists[i] = dist_sq;
            total_weight += min_dists[i];
        }

        uniform_real_distribution<float> prob_dist(0.0f, total_weight);
        float target = prob_dist(rng);
        float current_sum = 0.0f;
        int chosen_idx = 0;

        for (int i = 0; i < num_samples; i++) {
            current_sum += min_dists[i];
            if (current_sum >= target) {
                chosen_idx = i;
                break;
            }
        }
        coarse_centroids_.push_back(train_samples[chosen_idx].vec);
    }

    // Coarse Lloyd's k-means iterations (10 iterations)
    vector<int> assignments(num_samples, 0);

    for (int iter = 0; iter < 10; iter++) {
        for (int i = 0; i < num_samples; i++) {
            float min_d = numeric_limits<float>::max();
            int best_c = 0;
            for (int c=0; c<kclusters_; c++) {
                float d_sq = 0.0f;
                for (int d=0; d<dim_; d++) {
                    float diff = train_samples[i].vec[d]-coarse_centroids_[c][d];
                    d_sq += diff*diff;
                }
                if (d_sq < min_d) {
                    min_d = d_sq;
                    best_c = c;
                }
            }
            assignments[i] = best_c;
        }

        vector<vector<float>> new_centroids(kclusters_, vector<float>(dim_, 0.0f));
        vector<int> counts(kclusters_, 0);

        for (int i=0; i<num_samples; i++) {
            int c = assignments[i];
            counts[c]++;
            for (int d = 0; d<dim_; d++) {
                new_centroids[c][d] += train_samples[i].vec[d];
            }
        }

        for (int c=0; c<kclusters_; c++) {
            if (counts[c] > 0) {
                for (int d=0; d<dim_; d++) {
                    coarse_centroids_[c][d] = new_centroids[c][d]/counts[c];
                }
            }
        }
    }

    // calculate Residuals for train samples
    vector<vector<float>> train_residuals(num_samples, vector<float>(dim_));
    for (int i = 0; i < num_samples; i++) {
        // find closest coarse centroid
        float min_d = numeric_limits<float>::max();
        int best_c = 0;
        for (int c=0; c<kclusters_;c++) {
            float d_sq = 0.0f;
            for (int d=0; d<dim_; d++) {
                float diff = train_samples[i].vec[d]-coarse_centroids_[c][d];
                d_sq += diff*diff;
            }
            if (d_sq < min_d) {
                min_d = d_sq;
                best_c = c;
            }
        }
        for (int d=0; d<dim_; d++) 
            train_residuals[i][d] = train_samples[i].vec[d]-coarse_centroids_[best_c][d]; 
    }

    // train PQ Codebooks (M sub-spaces, k_sub_ centroids)
    int actual_k_sub = min(k_sub_, num_samples);
    codebooks_.assign(M_, vector<vector<float>>(actual_k_sub, vector<float>(d_sub_, 0.0f)));

    for (int m=0; m<M_; m++) {
        int offset = m*d_sub_;

        // k-means++ initialization for m-th sub-space
        uniform_int_distribution<int> sub_dist(0, num_samples-1);
        for (int d=0; d<d_sub_; d++) {
            codebooks_[m][0][d] = train_residuals[sub_dist(rng)][offset+d];
        }

        for (int k_idx=1; k_idx < actual_k_sub; k_idx++) {
            vector<float> sub_min_dists(num_samples, numeric_limits<float>::max());
            float sub_total_weight = 0.0f;

            for (int i=0; i<num_samples; i++) {
                for (int c=0; c<k_idx; c++) {
                    float d_sq = 0.0f;
                    for (int d=0; d<d_sub_; d++) {
                        float diff = train_residuals[i][offset+d]-codebooks_[m][c][d];
                        d_sq += diff * diff;
                    }
                    if (d_sq < sub_min_dists[i]) sub_min_dists[i] = d_sq;
                }
                sub_total_weight += sub_min_dists[i];
            }

            if (sub_total_weight <= 0.0f) {
                for (int d=0; d<d_sub_; d++) {
                    codebooks_[m][k_idx][d] = train_residuals[sub_dist(rng)][offset+d];
                }
                continue;
            }

            uniform_real_distribution<float> prob_dist(0.0f, sub_total_weight);
            float target = prob_dist(rng);
            float current_sum = 0.0f;
            int chosen_i = 0;

            for (int i=0; i<num_samples; i++) {
                current_sum += sub_min_dists[i];
                if (current_sum >= target) {
                    chosen_i = i;
                    break;
                }
            }

            for (int d=0; d<d_sub_; d++) {
                codebooks_[m][k_idx][d] = train_residuals[chosen_i][offset+d];
            }
        }

        // Lloyd's k-means iterations (10 iterations) in m-th sub-space
        for (int iter = 0; iter < 10; iter++) {
            vector<vector<float>> new_sub_centroids(actual_k_sub, vector<float>(d_sub_, 0.0f));
            vector<int> sub_counts(actual_k_sub, 0);

            for (int i = 0; i<num_samples; i++) {
                float min_d = numeric_limits<float>::max();
                int best_c = 0;
                for (int c=0; c<actual_k_sub; c++) {
                    float d_sq = 0.0f;
                    for (int d=0; d<d_sub_; d++) {
                        float diff = train_residuals[i][offset+d]-codebooks_[m][c][d];
                        d_sq += diff * diff;
                    }
                    if (d_sq < min_d) {
                        min_d = d_sq;
                        best_c = c;
                    }
                }
                sub_counts[best_c]++;
                for (int d = 0; d < d_sub_; d++) {
                    new_sub_centroids[best_c][d] += train_residuals[i][offset + d];
                }
            }

            for (int c = 0; c < actual_k_sub; c++) {
                if (sub_counts[c] > 0) {
                    for (int d = 0; d < d_sub_; d++) {
                        codebooks_[m][c][d] = new_sub_centroids[c][d] / sub_counts[c];
                    }
                }
            }
        }
    }

    // population of Inverted Lists with compresses PQ codes for all vectors of database
    inverted_lists_.assign(kclusters_, vector<PQEntry>());

    for (int i=0; i<num_total; i++) {
        // find closest coarse centroid
        float min_d = numeric_limits<float>::max();
        int best_c = 0;
        for (int c=0; c<kclusters_; c++) {
            float d_sq = 0.0f;
            for (int d=0; d<dim_; d++) {
                float diff = database[i].vec[d]-coarse_centroids_[c][d];
                d_sq += diff*diff;
            }
            if (d_sq < min_d) {
                min_d = d_sq;
                best_c = c;
            }
        }

        // calculate residual
        vector<float> res(dim_);
        for (int d=0; d<dim_; d++) {
            res[d] = database[i].vec[d]-coarse_centroids_[best_c][d];
        }

        // encoding to M bytes
        vector<uint8_t> pq_code(M_);
        for (int m=0; m<M_; m++) {
            int offset = m*d_sub_;
            float min_sub_d = numeric_limits<float>::max();
            uint8_t best_sub_c = 0;

            for (int c=0; c<(int)codebooks_[m].size(); c++) {
                float d_sq = 0.0f;
                for (int d=0; d<d_sub_; d++) {
                    float diff = res[offset+d]-codebooks_[m][c][d];
                    d_sq += diff*diff;
                }
                if (d_sq < min_sub_d) {
                    min_sub_d = d_sq;
                    best_sub_c = static_cast<uint8_t>(c);
                }
            }
            pq_code[m] = best_sub_c;
        }

        inverted_lists_[best_c].push_back({(size_t)i, pq_code});
    }
}

vector<SearchResult> IVFPQSearch::search(
    const vector<float>& query_vec,
    const vector<ImageEntry>& database,
    size_t top_N) const 
{
    // find distances of query for all coarse centroids
    vector<pair<float, int>> centroid_dists;
    centroid_dists.reserve(kclusters_);

    for (int c=0; c<kclusters_; c++) {
        float d_sq = 0.0f;
        for (int d=0; d<dim_; d++) {
            float diff = query_vec[d]-coarse_centroids_[c][d];
            d_sq += diff*diff;
        }
        centroid_dists.push_back({d_sq, c});
    }

    int actual_nprobe = min(nprobe_, kclusters_);
    partial_sort(centroid_dists.begin(), centroid_dists.begin() + actual_nprobe, centroid_dists.end(),
        [](const pair<float, int>& a, const pair<float, int>& b) {
            return a.first<b.first;
        });

    vector<SearchResult> candidates_results;

    // search Asymmetric Distance Computation (ADC) in nprobe clusters
    for (int p = 0; p < actual_nprobe; p++) {
        int c_idx = centroid_dists[p].second;

        // residual of query relative to the specific coarse centroid        
        vector<float> query_res(dim_);
        for (int d=0; d<dim_; d++) {
            query_res[d] = query_vec[d] - coarse_centroids_[c_idx][d];
        }

        // make Look-Up Table (LUT) M x k_sub
        int k_sub_actual = codebooks_[0].size();
        vector<vector<float>> lut(M_, vector<float>(k_sub_actual, 0.0f));

        for (int m=0; m<M_; m++) {
            int offset= m*d_sub_;
            for (int c=0; c<k_sub_actual; c++) {
                float d_sq = 0.0f;
                for (int d=0; d<d_sub_; d++) {
                    float diff = query_res[offset+d]-codebooks_[m][c][d];
                    d_sq += diff*diff;
                }
                lut[m][c] = d_sq;
            }
        }

        // calculate approximate distances with quick indexing in LUT
        for (const auto& entry : inverted_lists_[c_idx]) {
            float approx_dist_sq = 0.0f;
            for (int m=0; m<M_; m++) {
                uint8_t code = entry.pq_code[m];
                approx_dist_sq += lut[m][code];
            }
            candidates_results.push_back({database[entry.db_idx].id, sqrtf(approx_dist_sq)});
        }
    }

    // partial sort for Top-N
    size_t n = min(top_N, candidates_results.size());
    partial_sort(candidates_results.begin(), candidates_results.begin() + n, candidates_results.end(),
        [](const SearchResult& a, const SearchResult& b) {
            return a.distance<b.distance;
        });

    candidates_results.resize(n);
    return candidates_results;
}

vector<vector<SearchResult>> IVFPQSearch::search_all(const VectorDatabase& db, size_t top_N) const 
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