#include "image_search/exact_search.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <fstream>
#include <unordered_set>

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

// calculate Recall@N comparing approx_results and ground_truth_results
float ExactSearch::compute_recall_at_N(
    const vector<vector<SearchResult>>& ground_truth,
    const vector<vector<SearchResult>>& approx_results,
    size_t N) 
{
    if (ground_truth.empty() || approx_results.empty()) return 0.0f;

    double total_recall = 0.0;
    size_t num_queries = ground_truth.size();

    for (size_t q=0; q<num_queries; q++) {
        unordered_set<string> gt_set;
        size_t actual_N = min(N, ground_truth[q].size());
        for (size_t i=0; i<actual_N; i++)
            gt_set.insert(ground_truth[q][i].image_id);

        size_t matches = 0;
        size_t approx_N = min(N, approx_results[q].size());
        for (size_t i=0; i<approx_N; i++) {
            if (gt_set.count(approx_results[q][i].image_id)>0)
                matches++;
        }

        if (actual_N > 0) total_recall += static_cast<double>(matches)/actual_N;
    }

    return static_cast<float>(total_recall / num_queries);
}

void ExactSearch::print_detailed_metrics(
    const VectorDatabase& db,
    const vector<vector<SearchResult>>& ground_truth,
    const vector<vector<SearchResult>>& approx_results) 
{
    float recall5 = compute_recall_at_N(ground_truth, approx_results, 5);
    float recall10 = compute_recall_at_N(ground_truth, approx_results, 10);
    float map10 = compute_map10(db, approx_results);

    cout << "\n=== OVERALL METRICS ===" << endl;
    cout << "Recall@5:  " << recall5 << endl;
    cout << "Recall@10: " << recall10 << endl;
    cout << "mAP@10:    " << map10 << endl;

    // Illumination vs Viewpoint
    vector<vector<SearchResult>> gt_ill, approx_ill;
    vector<vector<SearchResult>> gt_view, approx_view;
    VectorDatabase db_ill = db, db_view = db;
    db_ill.query_images.clear();
    db_view.query_images.clear();

    for (size_t q=0; q<db.query_images.size(); q++) {
        string q_id = db.query_images[q].id;
        // check if sequence is Illumination (starts with 'i_')
        if (q_id.rfind("i_", 0) == 0 || q_id.find("/i_") != string::npos) {
            db_ill.query_images.push_back(db.query_images[q]);
            gt_ill.push_back(ground_truth[q]);
            approx_ill.push_back(approx_results[q]);
        } else {
            db_view.query_images.push_back(db.query_images[q]);
            gt_view.push_back(ground_truth[q]);
            approx_view.push_back(approx_results[q]);
        }
    }

    if (!approx_ill.empty()) {
        cout << "\n--- ILLUMINATION SEQUENCES (" << approx_ill.size() << " queries) ---" << endl;
        cout << "Recall@5:  " << compute_recall_at_N(gt_ill, approx_ill, 5) << endl;
        cout << "Recall@10: " << compute_recall_at_N(gt_ill, approx_ill, 10) << endl;
        cout << "mAP@10:    " << compute_map10(db_ill, approx_ill) << endl;
    }

    if (!approx_view.empty()) {
        cout << "\n--- VIEWPOINT SEQUENCES (" << approx_view.size() << " queries) ---" << endl;
        cout << "Recall@5:  " << compute_recall_at_N(gt_view, approx_view, 5) << endl;
        cout << "Recall@10: " << compute_recall_at_N(gt_view, approx_view, 10) << endl;
        cout << "mAP@10:    " << compute_map10(db_view, approx_view) << endl;
    }
}
} // namespace image_search