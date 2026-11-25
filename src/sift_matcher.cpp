#include "image_search/sift_matcher.hpp"
#include <Eigen/Dense>
#include <limits>
#include <algorithm>

using namespace std;

namespace image_search {

// using squared distances to avoid sqrt() calls in the inner loop
float SIFTMatcher::euclidean_dist_sq_128(const vector<float>& a, const vector<float>& b) {
    float sum = 0.0f;
    const float* pA = a.data();
    const float* pB = b.data();
    for (int i=0; i<128; i++) {
        float diff = pA[i]-pB[i];
        sum += diff*diff;
    }
    return sum;
}

// Exhaustive nearest-neighbor SIFT matching with Lowe's Ratio Test
// accept match only when its best match distance d1 is much
// smaller than the second best match distance d2
vector<PointMatch> SIFTMatcher::match(
    const ImageEntry& query,
    const ImageEntry& candidate,
    double rho) 
{
    vector<PointMatch> matches;

    const size_t nQ = query.descriptors.size();
    const size_t nC = candidate.descriptors.size();

    // Lowe's ratio test needs at least 2 candidate descriptors to define d1 and d2
    if (nQ == 0 || nC < 2) return matches;

    // pack descriptors into Eigen matrices Q (nQ x 128) and C (nC x 128)
    Eigen::MatrixXf Q(nQ, 128);
    for (size_t i = 0; i < nQ; i++) 
        Q.row(i) = Eigen::Map<const Eigen::RowVectorXf>(query.descriptors[i].data(), 128);

    Eigen::MatrixXf C(nC, 128);
    for (size_t j = 0; j < nC; j++) 
        C.row(j) = Eigen::Map<const Eigen::RowVectorXf>(candidate.descriptors[j].data(), 128);

    // vectorized pairwise squared Euclidean distance matrix
    Eigen::VectorXf q_norm_sq = Q.rowwise().squaredNorm();
    Eigen::VectorXf c_norm_sq = C.rowwise().squaredNorm();
    Eigen::MatrixXf dist_sq = (-2.0f *(Q*C.transpose()));
    dist_sq.colwise() += q_norm_sq;
    dist_sq.rowwise() += c_norm_sq.transpose();

    const float rho_sq = static_cast<float>(rho*rho);
    matches.reserve(nQ);

    for (size_t i = 0; i < nQ; i++) {
        float best_d1_sq = numeric_limits<float>::max();
        float best_d2_sq = numeric_limits<float>::max();
        size_t best_j = 0;

        for (size_t j = 0; j < nC; j++) {
            float d_sq = max(0.0f, dist_sq(i, j));
            if (d_sq < best_d1_sq) {
                best_d2_sq = best_d1_sq;
                best_d1_sq = d_sq;
                best_j = j;
            } else if (d_sq < best_d2_sq) 
                best_d2_sq = d_sq;
        }

        // accept match if it passes Lowe's ratio test
        if (best_d1_sq < rho_sq * best_d2_sq) {
            matches.push_back({query.keypoints[i], candidate.keypoints[best_j]});
        }
    }

    return matches;
}

} // namespace image_search