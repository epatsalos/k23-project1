#pragma once

#include <vector>
#include "image_search/dataset_vectorizer.hpp"
#include "image_search/homography.hpp"

namespace image_search {

class SIFTMatcher {
public:
    // matches 128D SIFT descriptors from Query (Q) against Candidate (I) using Lowe's Ratio Test
    // for each query descriptor finds the 1st and 2nd nearest neighbors in I (d1<=d2)
    // and keeps the correspondence if d1<rho*d2 (implemented using squared distances: D1 < rho^2 * D2).
    static std::vector<PointMatch> match(
        const ImageEntry& query,
        const ImageEntry& candidate,
        double rho
    );

private:
    // computes squared Euclidean distance ||a-b||_2^2 between two 128D SIFT vectors
    static float euclidean_dist_sq_128(const std::vector<float>& a, const std::vector<float>& b);
};

} // namespace image_search