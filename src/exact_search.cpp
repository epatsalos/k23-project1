#include "image_search/exact_search.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <fstream>

using namespace std;

namespace image_search {

float ExactSearch::euclidean_distance_sq(const vector<float>& a, const vector<float>& b) {
    float sum = 0.0f;
    size_t dim = a.size();
    const float* pA = a.data();
    const float* pB = b.data();

    for (size_t i = 0; i < dim; ++i) {
        float diff = pA[i] - pB[i];
        sum += diff * diff;
    }
    return sum;
}

string ExactSearch::extract_sequence_name(const string& image_id) {
    size_t pos = image_id.find('/');
    if (pos != string::npos) {
        return image_id.substr(0, pos);
    }
    return image_id; // for the distractors
}

vector<SearchResult> ExactSearch::search(
    const vector<float>& query_vec,
    const vector<ImageEntry>& database,
    size_t top_N) 
{
    vector<SearchResult> all_results;
    all_results.reserve(database.size());

    // calculate distance for all queries
    for (const auto& entry : database) {
        float dist_sq = euclidean_distance_sq(query_vec, entry.vec);
        all_results.push_back({entry.id, sqrtf(dist_sq)});
    }

    // partial sort to take the N closests
    size_t n = min(top_N, all_results.size());
    partial_sort(all_results.begin(), all_results.begin()+n, all_results.end(),
        [](const SearchResult& a, const SearchResult& b) {
            return a.distance < b.distance;
        });

    all_results.resize(n);
    return all_results;
}

vector<vector<SearchResult>> ExactSearch::search_all(
    const VectorDatabase& db,
    size_t top_N) 
{
    vector<vector<SearchResult>> all_query_results;
    all_query_results.reserve(db.query_images.size());

    for (const auto& q_entry : db.query_images) {
        auto res = search(q_entry.vec, db.database_images, top_N);
        all_query_results.push_back(move(res));
    }

    return all_query_results;
}

float ExactSearch::compute_map10(
    const VectorDatabase& db,
    const vector<vector<SearchResult>>& all_results) 
{
    float total_ap = 0.0f;
    size_t num_queries = db.query_images.size();

    for (size_t i=0; i<num_queries; i++) {
        string q_seq = extract_sequence_name(db.query_images[i].id);
        const auto& results = all_results[i];

        int relevant_found = 0;
        float current_ap = 0.0f;

        for (size_t k=0; k<results.size(); k++) {
            string res_seq = extract_sequence_name(results[k].image_id);
            if (res_seq == q_seq) {
                relevant_found++;
                float precision_at_k = static_cast<float>(relevant_found) / (k+1);
                current_ap += precision_at_k;
            }
        }

        // HPatches has 5 similar images per sequence
        total_ap += (current_ap / 5.0f);
    }

    return num_queries > 0 ? (total_ap/num_queries) : 0.0f;
}

void ExactSearch::write_output_file(
    const string& filename,
    const VectorDatabase& db,
    const vector<vector<SearchResult>>& all_results,
    float map10,
    double query_time_ms) 
{
    ofstream out(filename);
    if (!out.is_open()) return;

    for (size_t i=0; i<db.query_images.size(); i++) {
        out<<"Query: "<<db.query_images[i].id <<"\n";
        for (const auto& res : all_results[i]) {
            out<<res.image_id<<" "<<res.distance<<"\n";
        }
        out<<"\n";
    }

    out<<"mAP@10: "<<map10<<"\n";
    out<<"Average Query Time (ms): " <<query_time_ms<<"\n";
}

} // namespace image_search