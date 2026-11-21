#include "image_search/sift_matcher.hpp"
#include <limits>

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
// accept match (q_i, c_j*) only when its best match distance d1 is much
// smaller than the second best match distance d2: D1<ρ^2 *D2 (default ρ = 0.8)
vector<PointMatch> SIFTMatcher::match(
    const ImageEntry& query,
    const ImageEntry& candidate,
    double rho) 
{
    vector<PointMatch> matches;

    // Lowe's ratio test: at least 2 candidate descriptors to define d1 and d2
    if (query.descriptors.empty() || candidate.descriptors.size() < 2)
        return matches;

    const double rho_sq = rho*rho;
    matches.reserve(query.descriptors.size());

    for (size_t i=0; i < query.descriptors.size(); i++) {
        float best_d1_sq = numeric_limits<float>::max();
        float best_d2_sq = numeric_limits<float>::max();
        size_t best_j = 0;

        // scan all descriptors in candidate image I to track top-2 closest neighbors
        for (size_t j=0; j < candidate.descriptors.size(); j++) {
            float d_sq = euclidean_dist_sq_128(query.descriptors[i], candidate.descriptors[j]);
            if (d_sq < best_d1_sq) {
                best_d2_sq = best_d1_sq;
                best_d1_sq = d_sq;
                best_j = j;
            } else if (d_sq < best_d2_sq) best_d2_sq = d_sq;
        }

        // accept match if it passes Lowe's ratio test
        if (static_cast<double>(best_d1_sq) < rho_sq * static_cast<double>(best_d2_sq)) {
            matches.push_back({query.keypoints[i], candidate.keypoints[best_j]});
        }
    }

    return matches;
}

} // namespace image_search