#pragma once

#include <vector>
#include <string>
#include <opencv2/opencv.hpp>
#include "image_search/config.hpp"
#include "image_search/split_reader.hpp"

namespace image_search {

class VocabularyManager {
private:
    int K_ = 256;
    std::vector<std::vector<float>> centroids_; // K centers distance 128 

    // k-means (k-means++ init + Lloyd's algorithm)
    void run_custom_kmeans(const std::vector<std::vector<float>>& dataset, int K, int max_iters=50);
    
    // Euclidean distance between two 128-dimensional vectors
    static float euclidean_distance_sq(const std::vector<float>& a, const std::vector<float>& b);

public:
    // train vocabulary (K centers) using the 'train' images
    void train(const Config& cfg, const DatasetSplit& split);

    // make the SIFT descriptors into a vecctor x_I in R^K
    std::vector<float> compute_image_vector(const std::vector<std::vector<float>>& descriptors) const;
    
    // return centers (K x 128)
    const std::vector<std::vector<float>>& get_centroids() const {return centroids_;}
};

} // namespace image_search