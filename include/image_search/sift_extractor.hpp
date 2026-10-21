#pragma once
#include <opencv2/opencv.hpp>

namespace image_search {
    class SIFTExtractor {
    public:
    SIFTExtractor(); // constructor
        // reads image, extracts SIFT and returns std::vector<std::vector<float>>
        std::vector<std::vector<float>> extract(const std::string& image_path) const;
    };
}
