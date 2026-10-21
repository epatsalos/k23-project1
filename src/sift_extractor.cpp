#include "image_search/sift_extractor.hpp"
#include <opencv2/opencv.hpp>

using namespace std;

namespace image_search {

SIFTExtractor::SIFTExtractor() {}

vector<vector<float>> SIFTExtractor::extract(const string& image_path) const {
    vector<vector<float>> result;

    cv::Mat gray = cv::imread(image_path, cv::IMREAD_GRAYSCALE);
    if (gray.empty()) return result;

    auto sift = cv::SIFT::create();
    vector<cv::KeyPoint> keypoints;
    cv::Mat cv_descriptors;
    sift->detectAndCompute(gray, cv::noArray(), keypoints, cv_descriptors);

    if (cv_descriptors.empty()) return result;

    // convert to std::vector<std::vector<float>>
    int rows = cv_descriptors.rows;
    int cols = cv_descriptors.cols; // 128
    result.resize(rows, vector<float>(cols));

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            result[r][c] = cv_descriptors.at<float>(r, c);
        }
    }

    return result;
}

} // namespace image_search