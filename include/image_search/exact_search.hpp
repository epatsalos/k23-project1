#pragma once

#include <vector>
#include <string>
#include "image_search/dataset_vectorizer.hpp"

namespace image_search {

struct SearchResult {
    std::string image_id; // ID of the image from the database (e.g. "i_ajuntament/2.ppm")
    float distance;       //euclidian distance from query
};

class ExactSearch {
public:
    // returns the N closest neighbors for a specific query
    static std::vector<SearchResult> search(
        const std::vector<float>& query_vec,
        const std::vector<ImageEntry>& database,
        size_t top_N
    );

    // searches for every query in the database
    static std::vector<std::vector<SearchResult>> search_all(
        const VectorDatabase& db,
        size_t top_N
    );

    // calculate mAP@10 for every query
    static float compute_map10(
        const VectorDatabase& db,
        const std::vector<std::vector<SearchResult>>& all_results
    );

    // saves results in output.txt
    static void write_output_file(
        const std::string& filename,
        const VectorDatabase& db,
        const std::vector<std::vector<SearchResult>>& all_results,
        float map10,
        double query_time_ms
    );

    static void print_detailed_metrics(
        const VectorDatabase& db,
        const std::vector<std::vector<SearchResult>>& ground_truth,
        const std::vector<std::vector<SearchResult>>& approx_results
    );

    static float compute_recall_at_N(
        const std::vector<std::vector<SearchResult>>& ground_truth,
        const std::vector<std::vector<SearchResult>>& approx_results,
        size_t N
    );

private:
    static float euclidean_distance_sq(const std::vector<float>& a, const std::vector<float>& b);
    static std::string extract_sequence_name(const std::string& image_id);
};

} // namespace image_search