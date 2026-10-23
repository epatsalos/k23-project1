#include "image_search/vocabulary.hpp"
#include "image_search/sift_extractor.hpp"
#include <iostream>
#include <random>
#include <limits>
#include <cmath>
#include <algorithm>
#include <omp.h>


using namespace std;

namespace image_search {

float VocabularyManager::euclidean_distance_sq(const vector<float>& a, const vector<float>& b) {
    float sum = 0.0f;
    const float* pA = a.data();
    const float* pB = b.data();

    for (size_t i = 0; i < 128; i++) {
        float diff = pA[i]-pB[i];
        sum += diff*diff;
    }
    return sum;
}

void VocabularyManager::train(const Config& cfg, const DatasetSplit& split) {
    K_ = cfg.vocab_size;
    cout<<"Extracting SIFT descriptors for training vocabulary (K="<<K_<<", S="<<cfg.S<<") using OpenMP..."<<endl;

    vector<vector<float>> sampled_descriptors;

    /* 
     parallel iteration (with OpenMP) of all sequences of the train set
     to extract the characteristics-keypoints of each image,
     choose up to S descriptors for each image and
     convert them to std::vector<float> for the k-means
    */
    #pragma omp parallel
    {
        SIFTExtractor extractor;
        vector<vector<float>> thread_sampled;

        // pseudorandom number generator with seed per thread
        mt19937 rng(cfg.seed + omp_get_thread_num());

        #pragma omp for schedule(dynamic)
        for (size_t seq_idx=0; seq_idx < split.train_sequences.size(); seq_idx++) {
            const auto& seq = split.train_sequences[seq_idx];
            for (int img_idx=1; img_idx<=6; img_idx++) {
                string img_path = cfg.hp_path + "/" + seq + "/" + to_string(img_idx) + ".ppm";
                
                auto descriptors_vec = extractor.extract(img_path); // read image grayscale and extract SIFT descriptors
                if (descriptors_vec.empty()) continue; // if empty or not found

                // choose S random descriptors
                int num_desc = descriptors_vec.size();
                vector<int> indices(num_desc);
                for (int i = 0; i < num_desc; i++) 
                    indices[i] = i;
                
                // shuffle descriptors with mnt19937 rng
                shuffle(indices.begin(), indices.end(), rng);

                int take = min(num_desc, cfg.S);    // use S descriptors, use num_desc if found less
                for (int i=0; i < take; i++) {
                    thread_sampled.push_back(move(descriptors_vec[indices[i]]));
                }
            }
        }

        #pragma omp critical
        {
            sampled_descriptors.insert(sampled_descriptors.end(), 
                                     make_move_iterator(thread_sampled.begin()), 
                                     make_move_iterator(thread_sampled.end()));
        }
    }

    cout<<"Total sampled SIFT descriptors for training: "<<sampled_descriptors.size()<<endl;

    run_custom_kmeans(sampled_descriptors, K_);
}

void VocabularyManager::run_custom_kmeans(const vector<vector<float>>& dataset, int K, int max_iters) {
    if (dataset.empty()) return;

    size_t N = dataset.size();
    size_t dim = dataset[0].size();
    centroids_.assign(K, vector<float>(dim, 0.0f));

    mt19937 rng(42); // constant seed for k-means

    // k-means++ Initialization
    uniform_int_distribution<size_t> dist_init(0, N-1);
    centroids_[0] = dataset[dist_init(rng)];

    vector<float> min_dists(N, numeric_limits<float>::max());

    for (int k = 1; k < K; k++) {
        float total_weight = 0.0f;
        for (size_t i = 0; i < N; i++) {
            float d = euclidean_distance_sq(dataset[i], centroids_[k-1]);
            min_dists[i] = min(min_dists[i], d);
            total_weight += min_dists[i];
        }

        uniform_real_distribution<float> dist_prob(0.0f, total_weight);
        float r = dist_prob(rng);
        float cumulative = 0.0f;

        for (size_t i = 0; i < N; i++) {
            cumulative += min_dists[i];
            if (cumulative >= r) {
                centroids_[k] = dataset[i];
                break;
            }
        }
    }

    cout << "k-means++ initialization finished. Starting Lloyd's iterations..." << endl;

    // Lloyd's Algorithm (Slides 33 & 34)
    vector<int> assignments(N, -1);

    for (int iter = 0; iter < max_iters; iter++) {
        bool changed = false;

        // Assignment (Expectation): Assign each object to its nearest center
        for (size_t i = 0; i < N; i++) {
            float best_dist = numeric_limits<float>::max();
            int best_k = 0;

            for (int k = 0; k < K; k++) {
                float d = euclidean_distance_sq(dataset[i], centroids_[k]);
                if (d < best_dist) {
                    best_dist = d;
                    best_k = k;
                }
            }

            if (assignments[i] != best_k) {
                assignments[i] = best_k;
                changed = true;
            }
        }

        if (!changed && iter > 0) {
            cout << "k-means converged at iteration " << iter+1 << endl;
            break;
        }

        // Update (Maximization): Calculate mean per cluster, make it new center
        vector<vector<float>> new_centroids(K, vector<float>(dim, 0.0f));
        vector<int> counts(K, 0);

        for (size_t i = 0; i < N; i++) {
            int k = assignments[i];
            counts[k]++;
            for (size_t d = 0; d < dim; ++d) {
                new_centroids[k][d] += dataset[i][d];
            }
        }

        for (int k = 0; k < K; k++) {
            if (counts[k] > 0) {
                for (size_t d = 0; d < dim; d++) {
                    centroids_[k][d] = new_centroids[k][d]/counts[k];
                }
            }
        }
    }

    cout << "Custom k-means training complete." << endl;
}

vector<float> VocabularyManager::compute_image_vector(const vector<vector<float>>& descriptors) const {
    vector<float> hist(K_, 0.0f);
    if (descriptors.empty()) 
        return hist;

    size_t n_I=descriptors.size();

    for (size_t i = 0; i < n_I; i++) {
        float best_dist = numeric_limits<float>::max();
        int best_k = 0;

        for (int k = 0; k < K_; k++) {
            float d=euclidean_distance_sq(descriptors[i], centroids_[k]);
            if (d < best_dist) {
                best_dist = d;
                best_k = k;
            }
        }

        hist[best_k] += 1.0f;
    }

    // Normalization: h_j / n_I
    for (int k = 0; k < K_; k++) {
        hist[k] /= static_cast<float>(n_I);
    }

    return hist;
}

} // namespace image_search