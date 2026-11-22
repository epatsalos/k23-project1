#pragma once

#include <vector>
#include <random>
#include <Eigen/Dense>
#include "image_search/homography.hpp"

namespace image_search {

struct RANSACResult {
    bool success = false;
    Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
    int num_inliers = 0;
    double median_error = 0.0;
    std::vector<size_t> inlier_indices;
};

class RANSAC {
public:
    /* - repeatedly draws 4 random correspondences, rejects degenerate samples and fits Normalized DLT
       - scores hypotheses by inlier count (reprojection error < τ)
       - tightens the iteration cap when adaptive = true based on observed inlier ratio.
       - refits H on the winning consensus set and re-evaluates final inliers across all M matches.
    */ 
    static RANSACResult estimate(
        const std::vector<PointMatch>& matches,
        double tau,
        int T_max,
        double p,
        bool adaptive,
        std::mt19937& rng
    );

private:
    // computes the exact median of a non-empty vector using std::nth_element
    static double compute_median(std::vector<double>& values);
};

} // namespace image_search