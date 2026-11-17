#pragma once

#include <string>
#include <vector>
#include "image_search/config.hpp"
#include "image_search/split_reader.hpp"
#include "image_search/sift_extractor.hpp"
#include "image_search/vocabulary.hpp"

namespace image_search {

struct ImageEntry {
    std::string id;             // identifier (e.g., "i_ajuntament/1.ppm" or "mir1234.jpg")
    std::vector<float> vec;    // Normalized BoVW vector x_I in R^K
    int width = 0;                                     // image width (for 4-corner error)
    int height = 0;                                    // image height (for 4-corner error)
    std::vector<std::pair<double, double>> keypoints;  // (x, y) SIFT coordinates
    std::vector<std::vector<float>> descriptors;       // Raw 128D SIFT descriptors
};

struct VectorDatabase {
    std::vector<ImageEntry> database_images; // all database and distractor images
    std::vector<ImageEntry> query_images;    // all evaluation query images

    // boolean I/O for fast caching
    bool save_to_cache(const std::string& cache_path) const;
    bool load_from_cache(const std::string& cache_path);

    // 2nd cache (BoVW vectors + keypoints + raw 128D SIFT descriptors + image dimensions)
    bool save_geo_cache(const std::string& cache_path) const;
    bool load_geo_cache(const std::string& cache_path);
};

class DatasetVectorizer {
public:
    static VectorDatabase build_database(
        const Config& cfg,
        const DatasetSplit& split,
        const SIFTExtractor& extractor,
        const VocabularyManager& vocab,
        bool keep_raw_features = false
    );
};

} // namespace image_search