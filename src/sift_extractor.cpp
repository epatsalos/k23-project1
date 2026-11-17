#include "image_search/sift_extractor.hpp"
#include <opencv2/opencv.hpp>

using namespace std;

namespace image_search {

SIFTExtractor::SIFTExtractor() {}

vector<vector<float>> SIFTExtractor::extract(const string& image_path) const {
    return extract_with_keypoints(image_path).descriptors;
}

SIFTFeatures SIFTExtractor::extract_with_keypoints(const string& image_path) const {
    SIFTFeatures features;

    cv::Mat gray = cv::imread(image_path, cv::IMREAD_GRAYSCALE);
    if (gray.empty()) return features;

    features.width = gray.cols;
    features.height = gray.rows;

    auto sift = cv::SIFT::create();
    vector<cv::KeyPoint> keypoints;
    cv::Mat cv_descriptors;
    sift->detectAndCompute(gray, cv::noArray(), keypoints, cv_descriptors);

    if (cv_descriptors.empty()) return features;

    // convert to std::vector<std::vector<float>>
    int rows = cv_descriptors.rows;
    int cols = cv_descriptors.cols; // 128
    features.keypoints.resize(rows);
    features.descriptors.resize(rows, vector<float>(cols));

    for (int r = 0; r < rows; ++r) {
        features.keypoints[r] = {static_cast<double>(keypoints[r].pt.x), static_cast<double>(keypoints[r].pt.y)};
        for (int c = 0; c < cols; ++c) {
            features.descriptors[r][c] = cv_descriptors.at<float>(r, c);
        }
    }

    return features;
}

} // namespace image_search