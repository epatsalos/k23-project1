#pragma once

#include <vector>
#include <string>
#include <utility>
#include <Eigen/Dense>

namespace image_search {

struct PointMatch {
    std::pair<double, double> p_query; // (x, y) in Query image
    std::pair<double, double> p_cand;  // (u, v) in Candidate image
};

class HomographyEstimator {
public:
    static bool is_degenerate_four(const std::vector<PointMatch>& sample, double eps_col = 1e-4);

    static Eigen::Matrix3d compute_normalized_dlt(
        const std::vector<PointMatch>& matches,
        bool& valid
    );

    static bool is_valid_homography(const Eigen::Matrix3d& H, double eps_rank = 1e-12);

    static bool project_point(
        const Eigen::Matrix3d& H,
        const std::pair<double, double>& p,
        std::pair<double, double>& projected,
        double eps_proj = 1e-12
    );

    static double reprojection_error(
        const Eigen::Matrix3d& H,
        const PointMatch& m
    );

    static bool load_hpatches_gt(const std::string& filepath, Eigen::Matrix3d& H_gt);

    static bool compute_corner_error(
        const Eigen::Matrix3d& H_est,
        const Eigen::Matrix3d& H_gt,
        int img_width,
        int img_height,
        double& corner_error
    );

private:
    static bool compute_normalization_transform(
        const std::vector<std::pair<double, double>>& pts,
        Eigen::Matrix3d& T
    );
};

} // namespace image_search
