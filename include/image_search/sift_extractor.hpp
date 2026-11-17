#pragma once
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace image_search {

    struct SIFTFeatures {
    int width = 0;
    int height = 0;
    std::vector<std::pair<double, double>> keypoints; // (x,y) coordinates in double
    std::vector<std::vector<float>> descriptors;      // N x 128 SIFT descriptors
    };

    class SIFTExtractor {
    public:
    SIFTExtractor(); // constructor
        // reads image, extracts SIFT and returns std::vector<std::vector<float>>
        std::vector<std::vector<float>> extract(const std::string& image_path) const;        
        SIFTFeatures extract_with_keypoints(const std::string& image_path) const;
    };
}
