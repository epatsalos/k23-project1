#include "image_search/ransac.hpp"
#include <cmath>
#include <algorithm>
#include <limits>
#include <numeric>

using namespace std;

namespace image_search {

// computes exact median of reprojection errors 
// used for tie-breaking and final ranking 
double RANSAC::compute_median(vector<double>& values) {
    if (values.empty()) return numeric_limits<double>::infinity();
    size_t n = values.size();
    size_t mid = n/2;
    nth_element(values.begin(), values.begin() + mid, values.end());
    double med = values[mid];
    if (n%2==0) {
        auto max_it = max_element(values.begin(), values.begin() + mid);
        med = 0.5*(*max_it + med);
    }
    return med;
}

RANSACResult RANSAC::estimate(
    const vector<PointMatch>& matches,
    double tau,
    int T_max,
    double p,
    bool adaptive,
    mt19937& rng) 
{
    RANSACResult final_res;
    const size_t M = matches.size();

    // at least 4 correspondences to estimate a homography
    if (M < 4) return final_res;

    int limit = T_max;
    int best_inlier_count = -1;
    double best_median_err = numeric_limits<double>::infinity();
    vector<size_t> best_inliers;
    Eigen::Matrix3d best_H = Eigen::Matrix3d::Zero();

    vector<size_t> indices(M);
    iota(indices.begin(), indices.end(), 0);
    vector<PointMatch> sample(4);

    for (int t=1; t<=T_max; t++) {
        // stop early if adaptive iteration budget is reached
        if (t > limit) break;

        // draw 4 distinct random matches without replacement 
        for (int k=0; k<4; k++) {
            uniform_int_distribution<size_t> dist(k, M-1);
            size_t r = dist(rng);
            swap(indices[k], indices[r]);
            sample[k] = matches[indices[k]];
        }

        // skip collinear or duplicate point samples 
        if (HomographyEstimator::is_degenerate_four(sample)) continue;

        // estimate candidate homography H from the 4-point sample
        bool valid_H = false;
        Eigen::Matrix3d H = HomographyEstimator::compute_normalized_dlt(sample, valid_H);
        if (!valid_H) continue;

        // count consensus inliers  with reprojection error < τ
        vector<size_t> current_inliers;
        vector<double> current_errors;
        current_inliers.reserve(M);
        current_errors.reserve(M);

        for (size_t i=0; i<M; i++) {
            double err = HomographyEstimator::reprojection_error(H, matches[i]);
            if (err < tau) {
                current_inliers.push_back(i);
                current_errors.push_back(err);
            }
        }

        int count = static_cast<int>(current_inliers.size());
        if (count < 4) continue;

        double med_err = compute_median(current_errors);

        // update best hypothesis (max inlier count, tie-break with smaller median error)
        if (count > best_inlier_count || (count == best_inlier_count && med_err < best_median_err)) {
            best_inlier_count = count;
            best_median_err = med_err;
            best_inliers = move(current_inliers);
            best_H = H;

            // tighten max iterations based on current best inlier ratio
            if (adaptive) {
                double w_hat = static_cast<double>(best_inlier_count) / static_cast<double>(M);
                if (w_hat >= 1.0) {
                    limit = t; // all matches are inliers, stop iterating
                } else if (w_hat > 0.0) {
                    double w4 = pow(w_hat, 4);
                    double denom = log1p(-w4);
                    if (denom < 0.0) {
                        int T_new = static_cast<int>(ceil(log(1.0 - p) / denom));
                        if (T_new < limit) {
                            limit = max(t, T_new);
                        }
                    }
                }
            }
        }
    }

    // no valid consensus set of at least 4 inliers was found
    if (best_inlier_count < 4) return final_res;

    // refit homography using all inliers of the winning hypothesis
    vector<PointMatch> inlier_matches;
    inlier_matches.reserve(best_inliers.size());
    for (size_t idx : best_inliers) 
        inlier_matches.push_back(matches[idx]);

    bool valid_refit = false;
    Eigen::Matrix3d H_refit = HomographyEstimator::compute_normalized_dlt(inlier_matches, valid_refit);

    // recompute final inliers with refitted H (or fall back to best_H if refit fails)
    Eigen::Matrix3d H_to_eval = valid_refit ? H_refit : best_H;

    vector<size_t> final_inliers;
    vector<double> final_errors;
    final_inliers.reserve(M);
    final_errors.reserve(M);

    for (size_t i=0; i<M; i++) {
        double err = HomographyEstimator::reprojection_error(H_to_eval, matches[i]);
        if (err < tau) {
            final_inliers.push_back(i);
            final_errors.push_back(err);
        }
    }

    if (final_inliers.size() < 4) return final_res;

    final_res.success = true;
    final_res.H = H_to_eval;
    final_res.num_inliers = static_cast<int>(final_inliers.size());
    final_res.median_error = compute_median(final_errors);
    final_res.inlier_indices = move(final_inliers);

    return final_res;
}

} // namespace image_search