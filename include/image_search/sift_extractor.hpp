#pragma once
#include <opencv2/opencv.hpp>

namespace image_search {
    class SIFTExtractor {
    public:
        cv::Mat extract(const cv::Mat& image);
    };
}
