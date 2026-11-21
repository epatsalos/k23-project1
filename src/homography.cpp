#include "image_search/homography.hpp"
#include <Eigen/SVD>
#include <cmath>
#include <limits>
#include <fstream>
#include <algorithm>

using namespace std;

namespace image_search {

//checks if 3 points are duplicate or nearly collinear
static bool check_collinear_triplet(
    const pair<double, double>& a,
    const pair<double, double>& b,
    const pair<double, double>& c,
    double eps_col) 
{
    double ab_x = b.first-a.first;
    double ab_y = b.second-a.second;
    double ac_x = c.first-a.first;
    double ac_y = c.second-a.second;
    double bc_x = c.first-b.first;
    double bc_y = c.second-b.second;

    double d_ab = hypot(ab_x, ab_y);
    double d_ac = hypot(ac_x, ac_y);
    double d_bc = hypot(bc_x, bc_y);

    double L = max({d_ab, d_ac, d_bc});
    if (L <= 1e-12) return true; // duplicate points

    double cross = abs(ab_x * ac_y-ab_y * ac_x);
    double eta = cross/(L*L);
    return eta < eps_col;
}

// validates that a minimal 4-point RANSAC sample is in general position
// in a homography no 3 points are collinear in either image
bool HomographyEstimator::is_degenerate_four(const vector<PointMatch>& sample, double eps_col) {
    if (sample.size() != 4) return true;

    // all 4 possible point triplets
    const int triplets[4][3] = {
        {0, 1, 2},
        {0, 1, 3},
        {0, 2, 3},
        {1, 2, 3}
    };

    // check if collinear in both Query(x,y) and Candidate(u,v) coordinate frames
    for (int t=0; t<4; t++) {
        int i = triplets[t][0], j = triplets[t][1], k = triplets[t][2];
        if (check_collinear_triplet(sample[i].p_query, sample[j].p_query, sample[k].p_query, eps_col)) 
            return true;
        if (check_collinear_triplet(sample[i].p_cand, sample[j].p_cand, sample[k].p_cand, eps_col))
            return true;
    }

    return false;
}

// normalization matrix T (3x3):
// 1) move the centroid (mean_x, mean_y) to (0,0)
// 2) scale coordinates by sqrt(2)/mean_dist so average distance from (0,0) is sqrt(2)
bool HomographyEstimator::compute_normalization_transform(
    const vector<pair<double, double>>& pts, Eigen::Matrix3d& T) 
{
    size_t n = pts.size();
    if (n == 0) return false;

    //compute centroid
    double mean_x = 0.0, mean_y = 0.0;
    for (const auto& p : pts) {
        mean_x += p.first;
        mean_y += p.second;
    }
    mean_x /= static_cast<double>(n);
    mean_y /= static_cast<double>(n);

    //compute avg Euclidean distance from centroid
    double mean_dist = 0.0;
    for (const auto& p : pts) 
        mean_dist += hypot(p.first-mean_x, p.second-mean_y);

    mean_dist /= static_cast<double>(n);

    // guard against collapsed/identical points -> division by 0
    if (mean_dist <= 1e-12 || !isfinite(mean_dist)) 
        return false; // degenerate point spread

    double s = sqrt(2.0) / mean_dist;

    T << s,   0.0, -s * mean_x,
         0.0, s,   -s * mean_y,
         0.0, 0.0,  1.0;

    return true;
}

// compute the 3x3 projective homography H mapping Query -> Candidate using Normalized DLT
Eigen::Matrix3d HomographyEstimator::compute_normalized_dlt(
    const vector<PointMatch>& matches,
    bool& valid) 
{
    valid = false;
    size_t m = matches.size();
    if (m < 4) return Eigen::Matrix3d::Zero();

    // separate query and candidate coordinates to compute independent normalizations T and T'
    vector<pair<double, double>> pts_q(m), pts_c(m);
    for (size_t i=0; i<m; i++) {
        pts_q[i] = matches[i].p_query;
        pts_c[i] = matches[i].p_cand;
    }

    Eigen::Matrix3d T, T_prime;
    if (!compute_normalization_transform(pts_q, T) || !compute_normalization_transform(pts_c, T_prime))
        return Eigen::Matrix3d::Zero();
    
    // create 2m x 9 system A*h=0 on normalized coordinates
    Eigen::MatrixXd A(2 * m, 9);
    for (size_t i=0; i<m; i++) {
        Eigen::Vector3d pq(pts_q[i].first, pts_q[i].second, 1.0);
        Eigen::Vector3d pc(pts_c[i].first, pts_c[i].second, 1.0);

        Eigen::Vector3d pq_n = T * pq;
        Eigen::Vector3d pc_n = T_prime * pc;

        double x = pq_n(0);
        double y = pq_n(1);
        double u = pc_n(0);
        double v = pc_n(1);

        A.row(2*i)   << -x, -y, -1.0,  0.0,  0.0,  0.0, u*x, u*y, u;
        A.row(2*i+1) <<  0.0,  0.0,  0.0, -x, -y, -1.0, v*x, v*y, v;
    }

    // solve min ||A*h||_2 when ||h||_2 = 1 via SVD
    // Eigen orders singular values descending so the last column of V (col 8) gives the null-space vector    
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeFullV);
    Eigen::VectorXd h = svd.matrixV().col(8);

    // reshape 9-vector h -> 3x3 normalized homography H_n
    Eigen::Matrix3d H_n;
    H_n << h(0), h(1), h(2),
           h(3), h(4), h(5),
           h(6), h(7), h(8);

    // denormalize: H = T'^{-1}*H_n*T
    double s_p = T_prime(0, 0);
    if (abs(s_p) <= 1e-15) return Eigen::Matrix3d::Zero();
    double inv_s_p = 1.0 / s_p;
    Eigen::Matrix3d T_prime_inv;
    T_prime_inv << inv_s_p, 0.0,     -T_prime(0, 2) * inv_s_p,
                   0.0,     inv_s_p, -T_prime(1, 2) * inv_s_p,
                   0.0,     0.0,      1.0;

    Eigen::Matrix3d H = T_prime_inv * H_n * T;

    // normalize scale so H(2,2)=1 if not zero
    if (abs(H(2, 2)) > 1e-12) 
        H /= H(2, 2);

    if (!is_valid_homography(H))
        return Eigen::Matrix3d::Zero(); // final rank

    valid = true;
    return H;
}

// verifies that:
// 1. all 9 entries are finite (no NaN/Inf)
// 2. condition number check through singular values: σ_3/σ_1 > ε_rank
bool HomographyEstimator::is_valid_homography(const Eigen::Matrix3d& H, double eps_rank) {
    
    if (!H.allFinite()) return false;

    Eigen::JacobiSVD<Eigen::Matrix3d> svd(H);
    const auto& sv = svd.singularValues();
    if (sv(0) <= 0.0 || !isfinite(sv(0)) || !isfinite(sv(2))) return false;
    if ((sv(2) / sv(0)) <= eps_rank) return false;

    return true;
}

// applies projective mapping pi(H * [x, y, 1]^T) = (a/c, b/c).
// guards against points mapping near the line at infinity (c->0) by checking:
// |c|>ε_proj*||H_{3,:}||_2 * ||p_tilde||_2.
bool HomographyEstimator::project_point(
    const Eigen::Matrix3d& H,
    const pair<double, double>& p,
    pair<double, double>& projected,
    double eps_proj) 
{
    Eigen::Vector3d p_tilde(p.first, p.second, 1.0);
    Eigen::Vector3d res = H * p_tilde;

    double c = res(2);
    double row3_norm = H.row(2).norm();
    double p_norm = p_tilde.norm();

    // denominator check
    if (abs(c) <= eps_proj * row3_norm * p_norm) return false;

    double u = res(0)/c;
    double v = res(1)/c;
    if (!isfinite(u) || !isfinite(v)) return false;

    projected = {u,v};
    return true;
}

// computes forward symmetric-free reprojection error ||p_cand - pi(H * p_query)||_2 in pixels
// returns +inf if projection fails so invalid points are never counted as RANSAC inliers
double HomographyEstimator::reprojection_error(const Eigen::Matrix3d& H, const PointMatch& m) {
    pair<double, double> proj;
    if (!project_point(H, m.p_query, proj)) 
        return numeric_limits<double>::infinity();

    return hypot(m.p_cand.first-proj.first, m.p_cand.second-proj.second);
}

// reads a 3x3 homography matrix from an HPatches sequence file (e.g. H_1_2)
bool HomographyEstimator::load_hpatches_gt(const string& filepath, Eigen::Matrix3d& H_gt) {
    ifstream in(filepath);
    if (!in.is_open()) return false;

    for (int r=0; r<3; r++) {
        for (int c=0; c<3; c++) {
            if (!(in >> H_gt(r, c))) return false;
        }
    }
    return H_gt.allFinite();
}

// evaluates homography accuracy on HPatches via mean 4-corner transfer error (in pixels):
// projects the 4 query image corners (0,0), (w-1,0), (w-1,h-1), (0,h-1) under both H_est and H_gt
// and averages their Euclidean distances
bool HomographyEstimator::compute_corner_error(
    const Eigen::Matrix3d& H_est,
    const Eigen::Matrix3d& H_gt,
    int img_width,
    int img_height,
    double& corner_error) 
{
    if (img_width <= 0 || img_height <= 0) return false;

    const pair<double, double> corners[4] = {
        {0.0, 0.0},
        {static_cast<double>(img_width-1), 0.0},
        {static_cast<double>(img_width-1), static_cast<double>(img_height-1)},
        {0.0, static_cast<double>(img_height-1)}
    };

    double sum_err = 0.0;
    for (int i=0; i<4; i++) {
        pair<double, double> proj_est, proj_gt;
        if (!project_point(H_est, corners[i], proj_est) || !project_point(H_gt, corners[i], proj_gt))
            return false;

        sum_err += hypot(proj_est.first-proj_gt.first, proj_est.second-proj_gt.second);
    }

    corner_error = sum_err/4.0;
    return isfinite(corner_error);
}
}