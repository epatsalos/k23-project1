#include <iostream>
#include <fstream>
#include <iomanip>
#include <chrono>
#include <filesystem>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <limits>
#include <random>
#include <string>
#include <vector>
#include <unordered_map>

#include "image_search/config.hpp"
#include "image_search/split_reader.hpp"
#include "image_search/sift_extractor.hpp"
#include "image_search/vocabulary.hpp"
#include "image_search/dataset_vectorizer.hpp"
#include "image_search/exact_search.hpp"
#include "image_search/lsh_search.hpp"
#include "image_search/hypercube_search.hpp"
#include "image_search/ivfflat_search.hpp"
#include "image_search/ivfpq_search.hpp"
#include "image_search/sift_matcher.hpp"
#include "image_search/homography.hpp"
#include "image_search/ransac.hpp"

using namespace std;
namespace fs = std::filesystem;

namespace {

// store stage 1 rank alongside stage 2 geometric verification outputs
// keep initial_rank so failed RANSAC candidates keep their original BoVW order
struct VerifiedCandidate {
    int db_index = -1;
    string image_id;
    float bovw_distance = 0.0f;
    int initial_rank = 0;         // 1-based rank in L0(Q)
    int num_matches = 0;          // M: correspondences that pass Lowe's ratio test
    bool valid_homography = false;
    int num_inliers = 0;          // 0 when RANSAC fails or M<4
    double median_error = numeric_limits<double>::infinity();
    Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
    bool has_corner_error = false;
    double corner_error = numeric_limits<double>::infinity();
};

string method_to_string(image_search::SearchMethod m) {
    switch (m) {
        case image_search::SearchMethod::EXACT:     return "Exact";
        case image_search::SearchMethod::LSH:       return "LSH";
        case image_search::SearchMethod::HYPERCUBE: return "Hypercube";
        case image_search::SearchMethod::IVFFLAT:   return "IVFFlat";
        case image_search::SearchMethod::IVFPQ:     return "IVFPQ";
        default:                                    return "Unknown";
    }
}

// extract sequence name from ID ("i_ajuntament/1.ppm" -> "i_ajuntament", "" for distractors)
string extract_sequence_name(const string& image_id) {
    size_t slash_pos = image_id.find('/');
    if (slash_pos == string::npos) return "";
    return image_id.substr(0, slash_pos);
}

// extract target image index j ("i_ajuntament/2.ppm" -> 2)
int extract_hpatches_image_index(const string& image_id) {
    string stem = fs::path(image_id).stem().string();
    try {
        return stoi(stem);
    } catch (...) {
        return -1;
    }
}

bool is_relevant(const string& query_seq, const string& cand_id) {
    if (query_seq.empty()) return false;
    return extract_sequence_name(cand_id) == query_seq;
}

// compute Recall@k for one query (normalized by 5)
double compute_query_recall_at_k(
    const string& query_seq,
    const vector<image_search::ImageEntry>& db_images,
    const vector<int>& ranked_db_indices,
    int k) 
{
    int found = 0;
    int limit = min(k, static_cast<int>(ranked_db_indices.size()));
    for (int i = 0; i < limit; i++) {
        if (is_relevant(query_seq, db_images[ranked_db_indices[i]].id)) 
            found++;
    }
    return static_cast<double>(found)/5.0;
}

// compute AP@10 for one query (normalized by 5)
double compute_query_ap_at_10(
    const string& query_seq,
    const vector<image_search::ImageEntry>& db_images,
    const vector<int>& ranked_db_indices) 
{
    int relevant_so_far = 0;
    double sum_prec = 0.0;
    int limit = min(10, static_cast<int>(ranked_db_indices.size()));
    for (int i = 0; i < limit; i++) {
        if (is_relevant(query_seq, db_images[ranked_db_indices[i]].id)) {
            relevant_so_far++;
            sum_prec += static_cast<double>(relevant_so_far)/static_cast<double>(i+1);
        }
    }
    return sum_prec/5.0;
}

} // namespace

int main(int argc, char* argv[]) {
    // parse command line arguments
    image_search::Config cfg = image_search::Config::parse_args(argc, argv);
    cfg.print();

    if (cfg.split_file.empty()) {
        cerr << "Error: Split file not specified (-split)." << endl;
        return 1;
    }
    // need at least 10 candidates so Before/After @10 metrics are well defined
    if (cfg.C < 10) {
        cerr << "Error: Candidate count -C must be >= 10 (got " << cfg.C << ")." << endl;
        return 1;
    }

    image_search::DatasetSplit split = image_search::SplitReader::read_split_file(cfg.split_file);

    image_search::VocabularyManager vocab;
    image_search::VectorDatabase db;

    // use a separate geo-cache because stage 2 also needs raw keypoints, descriptors and image dimensions
    string cache_dir = "cache";
    string geo_cache_file = cache_dir + "/db_geo_" + cfg.eval_set + "_K" + to_string(cfg.vocab_size)
                          + "_S" + to_string(cfg.S) + "_D" + to_string(cfg.D)
                          + "_seed" + to_string(cfg.seed) + ".bin";

    bool loaded_from_cache = false;

    if (cfg.use_cache && fs::exists(geo_cache_file)) {
        cout << "Loading BoVW + SIFT geometric cache: " << geo_cache_file << "..." << endl;
        if (db.load_geo_cache(geo_cache_file)) {
            loaded_from_cache = true;
            cout << "Successfully loaded " << db.database_images.size() << " DB images and "
                 << db.query_images.size() << " Query images from geo-cache!" << endl;
        }
    }

    if (!loaded_from_cache) {
        vocab.train(cfg, split);
        image_search::SIFTExtractor extractor;
        // pass true so build_database keeps raw SIFT features with BoVW vectors
        db = image_search::DatasetVectorizer::build_database(cfg, split, extractor, vocab, true);

        if (cfg.use_cache) {
            fs::create_directories(cache_dir);
            if (db.save_geo_cache(geo_cache_file))
                cout << "Saved BoVW + SIFT geometric cache to: " << geo_cache_file << endl;
        }
    }

    const size_t num_queries = db.query_images.size();
    if (num_queries == 0) {
        cerr << "Error: No query images loaded" << endl;
        return 1;
    }

    // stage 1 returns SearchResult with string image_ids, so map them to db indices for quick lookup
    unordered_map<string, int> id_to_db_idx;
    id_to_db_idx.reserve(db.database_images.size());
    for (size_t i = 0; i < db.database_images.size(); i++) 
        id_to_db_idx[db.database_images[i].id] = static_cast<int>(i);

    // retrieve top-C candidates L0(Q) using BoVW descriptors (index build time excluded from query time)
    vector<vector<image_search::SearchResult>> initial_candidates;
    double total_candidates_ms = 0.0;

    if (cfg.method == image_search::SearchMethod::EXACT) {
        cout << "Running Exact k-NN Search for top-" << cfg.C << " candidates..." << endl;
        auto t0 = chrono::high_resolution_clock::now();
        initial_candidates = image_search::ExactSearch::search_all(db, cfg.C);
        auto t1 = chrono::high_resolution_clock::now();
        total_candidates_ms = chrono::duration<double, milli>(t1 - t0).count();

    } else if (cfg.method == image_search::SearchMethod::LSH) {
        cout << "Building LSH Index (k=" << cfg.lsh_k << ", L=" << cfg.lsh_L
             << ", w=" << cfg.lsh_w << ")..." << endl;
        image_search::LSHSearch lsh(cfg.lsh_k, cfg.lsh_L, cfg.lsh_w, cfg.vocab_size, cfg.seed);
        lsh.build_index(db.database_images);

        cout << "Running LSH Search for top-" << cfg.C << " candidates..." << endl;
        auto t0 = chrono::high_resolution_clock::now();
        initial_candidates = lsh.search_all(db, cfg.C);
        auto t1 = chrono::high_resolution_clock::now();
        total_candidates_ms = chrono::duration<double, milli>(t1 - t0).count();

    } else if (cfg.method == image_search::SearchMethod::HYPERCUBE) {
        cout << "Building Hypercube Index (kproj=" << cfg.hypercube_kproj
             << ", w=" << cfg.hypercube_w << ", M=" << cfg.hypercube_M
             << ", probes=" << cfg.hypercube_probes << ")..." << endl;
        image_search::HypercubeSearch cube(
            cfg.hypercube_kproj, cfg.hypercube_w, cfg.hypercube_M,
            cfg.hypercube_probes, cfg.vocab_size, cfg.seed
        );
        cube.build_index(db.database_images);

        cout << "Running Hypercube Search for top-" << cfg.C << " candidates..." << endl;
        auto t0 = chrono::high_resolution_clock::now();
        initial_candidates = cube.search_all(db, cfg.C);
        auto t1 = chrono::high_resolution_clock::now();
        total_candidates_ms = chrono::duration<double, milli>(t1 - t0).count();

    } else if (cfg.method == image_search::SearchMethod::IVFFLAT) {
        cout << "Building IVFFlat Index (kclusters=" << cfg.ivfflat_kclusters
             << ", nprobe=" << cfg.ivfflat_nprobe << ")..." << endl;
        image_search::IVFFlatSearch ivfflat(
            cfg.ivfflat_kclusters, cfg.ivfflat_nprobe, cfg.vocab_size, cfg.seed
        );
        ivfflat.build_index(db.database_images);

        cout << "Running IVFFlat Search for top-" << cfg.C << " candidates..." << endl;
        auto t0 = chrono::high_resolution_clock::now();
        initial_candidates = ivfflat.search_all(db, cfg.C);
        auto t1 = chrono::high_resolution_clock::now();
        total_candidates_ms = chrono::duration<double, milli>(t1 - t0).count();

    } else if (cfg.method == image_search::SearchMethod::IVFPQ) {
        int k_sub = 1 << cfg.ivfpq_nbits;
        cout << "Building IVFPQ Index (kclusters=" << cfg.ivfpq_kclusters
             << ", nprobe=" << cfg.ivfpq_nprobe << ", M=" << cfg.ivfpq_M
             << ", nbits=" << cfg.ivfpq_nbits << " -> k_sub=" << k_sub << ")..." << endl;
        image_search::IVFPQSearch ivfpq(
            cfg.ivfpq_kclusters, cfg.ivfpq_nprobe, cfg.ivfpq_M,
            k_sub, cfg.vocab_size, cfg.seed
        );
        ivfpq.build_index(db.database_images);

        cout << "Running IVFPQ Search for top-" << cfg.C << " candidates..." << endl;
        auto t0 = chrono::high_resolution_clock::now();
        initial_candidates = ivfpq.search_all(db, cfg.C);
        auto t1 = chrono::high_resolution_clock::now();
        total_candidates_ms = chrono::duration<double, milli>(t1 - t0).count();
    }

    // geometric verification (Lowe's ratio test + RANSAC + normalized DLT) and re-ranking
    cout << "Running Geometric Verification & Re-ranking on top-" << cfg.C << " candidates..." << endl;

    vector<vector<VerifiedCandidate>> before_lists(num_queries);
    vector<vector<VerifiedCandidate>> reranked_lists(num_queries);
    vector<double> query_verify_ms(num_queries, 0.0);

    bool use_adaptive = (cfg.adaptive != 0);
    int completed_queries = 0;

    // parallelize across queries with dynamic scheduling since verification time varies with keypoint count
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t q = 0; q < num_queries; ++q) {
        const auto& query_entry = db.query_images[q];
        const auto& cands = initial_candidates[q];

        // per-query deterministic RNG keeps RANSAC thread-safe and reproducible regardless of thread scheduling
        mt19937 rng(static_cast<uint32_t>(cfg.seed + static_cast<int>(q)));

        auto v_start = chrono::high_resolution_clock::now();

        vector<VerifiedCandidate> verified;
        verified.reserve(cands.size());

        for (size_t idx = 0; idx < cands.size(); idx++) {
            auto it = id_to_db_idx.find(cands[idx].image_id);
            if (it == id_to_db_idx.end()) continue;

            int db_idx = it->second;
            const auto& cand_entry = db.database_images[db_idx];

            VerifiedCandidate vc;
            vc.db_index = db_idx;
            vc.image_id = cands[idx].image_id;
            vc.bovw_distance = cands[idx].distance;
            vc.initial_rank = static_cast<int>(idx) + 1;

            // SIFT descriptor matching with Lowe's ratio test
            vector<image_search::PointMatch> matches =
                image_search::SIFTMatcher::match(query_entry, cand_entry, cfg.rho);
            vc.num_matches = static_cast<int>(matches.size());

            // RANSAC + normalized DLT requires at least 4 point correspondences
            if (vc.num_matches >= 4) {
                image_search::RANSACResult r_res = image_search::RANSAC::estimate(
                    matches, cfg.tau, cfg.T_max, cfg.p, use_adaptive, rng
                );
                if (r_res.success) {
                    vc.valid_homography = true;
                    vc.num_inliers = r_res.num_inliers;
                    vc.median_error = r_res.median_error;
                    vc.H = r_res.H;
                }
            }

            verified.push_back(move(vc));
        }

        // re-rank L0(Q) -> L_reranked(Q):
        // valid homographies first -> more inliers -> lower median error -> original stage 1 rank
        vector<VerifiedCandidate> reranked = verified;
        sort(reranked.begin(), reranked.end(), [](const VerifiedCandidate& a, const VerifiedCandidate& b) {
            if (a.valid_homography != b.valid_homography) 
                return a.valid_homography > b.valid_homography;
            
            if (a.num_inliers != b.num_inliers) 
                return a.num_inliers > b.num_inliers;
            
            if (a.median_error != b.median_error) 
                return a.median_error < b.median_error;
            
            return a.initial_rank < b.initial_rank;
        });

        auto v_end = chrono::high_resolution_clock::now();
        query_verify_ms[q] = chrono::duration<double, milli>(v_end-v_start).count();

        before_lists[q] = move(verified);
        reranked_lists[q] = move(reranked);

        #pragma omp critical
        {
            completed_queries++;
            cout << "  Verified query " << completed_queries << "/" << num_queries
                 << " (" << query_entry.id << ", " << query_entry.keypoints.size()
                 << " kpts) in " << fixed << setprecision(1) << query_verify_ms[q] << " ms" << endl;
        }
    }

    // evaluate retrieval metrics (before vs after) and homography accuracy
    double sum_r5_before = 0.0, sum_r10_before = 0.0, sum_ap10_before = 0.0;
    double sum_r5_after = 0.0,  sum_r10_after = 0.0,  sum_ap10_after = 0.0;

    // separate tracking for illumination and viewpoint sequences
    double i_ap10_before = 0.0, i_ap10_after = 0.0; int i_count = 0;
    double v_ap10_before = 0.0, v_ap10_after = 0.0; int v_count = 0;

    // normalize homography rates by all 5*num_queries relevant pairs in the split (115 total) 
    const int total_relevant_pairs = 5 * static_cast<int>(num_queries);
    int relevant_in_top_c = 0;
    int valid_homographies = 0;
    int accurate_homographies_5px = 0;
    double sum_corner_error_px = 0.0;
    int valid_corner_eval_count = 0;

    for (size_t q = 0; q < num_queries; q++) {
        const auto& query_entry = db.query_images[q];
        string query_seq = extract_sequence_name(query_entry.id);

        vector<int> ranks_before, ranks_after;
        ranks_before.reserve(before_lists[q].size());
        ranks_after.reserve(reranked_lists[q].size());
        for (const auto& vc : before_lists[q]) ranks_before.push_back(vc.db_index);
        for (const auto& vc : reranked_lists[q]) ranks_after.push_back(vc.db_index);

        double r5_b  = compute_query_recall_at_k(query_seq, db.database_images, ranks_before, 5);
        double r10_b = compute_query_recall_at_k(query_seq, db.database_images, ranks_before, 10);
        double ap_b  = compute_query_ap_at_10(query_seq, db.database_images, ranks_before);

        double r5_a  = compute_query_recall_at_k(query_seq, db.database_images, ranks_after, 5);
        double r10_a = compute_query_recall_at_k(query_seq, db.database_images, ranks_after, 10);
        double ap_a  = compute_query_ap_at_10(query_seq, db.database_images, ranks_after);

        sum_r5_before += r5_b;   sum_r10_before += r10_b;   sum_ap10_before += ap_b;
        sum_r5_after  += r5_a;   sum_r10_after  += r10_a;   sum_ap10_after  += ap_a;

        if (!query_seq.empty() && query_seq[0] == 'i') {
            i_ap10_before += ap_b;
            i_ap10_after += ap_a;
            i_count++;
        } else if (!query_seq.empty() && query_seq[0] == 'v') {
            v_ap10_before += ap_b;
            v_ap10_after += ap_a;
            v_count++;
        }

            // skip distractors when measuring 4-corner pixel error        
            for (auto& vc : reranked_lists[q]) {
            const auto& cand_entry = db.database_images[vc.db_index];
            if (!is_relevant(query_seq, cand_entry.id)) continue;

            relevant_in_top_c++;
            if (vc.valid_homography) {
                valid_homographies++;

                int j_idx = extract_hpatches_image_index(cand_entry.id);
                if (j_idx >= 2 && !cfg.hp_path.empty()) {
                    string gt_path = cfg.hp_path + "/" + query_seq + "/H_1_" + to_string(j_idx);
                    Eigen::Matrix3d H_gt;
                    double c_err = 0.0;
                    if (image_search::HomographyEstimator::load_hpatches_gt(gt_path, H_gt) &&
                        image_search::HomographyEstimator::compute_corner_error(
                            vc.H, H_gt, query_entry.width, query_entry.height, c_err)) 
                    {
                        vc.has_corner_error = true;
                        vc.corner_error = c_err;
                        sum_corner_error_px += c_err;
                        valid_corner_eval_count++;
                        if (c_err < 5.0) {
                            accurate_homographies_5px++;
                        }
                    }
                }
            }
        }
    }

    double nq = static_cast<double>(num_queries);
    double mean_before_recall5  = sum_r5_before / nq;
    double mean_before_recall10 = sum_r10_before / nq;
    double mean_before_map10    = sum_ap10_before / nq;

    double mean_after_recall5   = sum_r5_after / nq;
    double mean_after_recall10  = sum_r10_after / nq;
    double mean_after_map10     = sum_ap10_after / nq;

    double valid_homography_rate = static_cast<double>(valid_homographies) / static_cast<double>(total_relevant_pairs);
    double accurate_homography_rate_5px = static_cast<double>(accurate_homographies_5px) / static_cast<double>(total_relevant_pairs);
    // average corner error only over pairs that produced a valid homography (otherwise print NA)
    bool has_mean_corner_error = (valid_corner_eval_count > 0);
    double mean_corner_error_px = has_mean_corner_error
        ? sum_corner_error_px / static_cast<double>(valid_corner_eval_count)
        : 0.0;

    double avg_candidates_ms = total_candidates_ms / nq;
    double total_verify_ms = accumulate(query_verify_ms.begin(), query_verify_ms.end(), 0.0);
    double avg_verify_ms = total_verify_ms / nq;
    double avg_total_ms = avg_candidates_ms + avg_verify_ms;

    // print summary
    cout << "\n==================== Geometric Verification Summary ====================" << endl;
    cout << fixed << setprecision(4);
    cout << "Method: " << method_to_string(cfg.method)
         << " | Eval Set: " << cfg.eval_set
         << " | C: " << cfg.C
         << " | rho: " << cfg.rho
         << " | tau: " << cfg.tau
         << " | T_max: " << cfg.T_max
         << " | p: " << cfg.p
         << " | adaptive: " << cfg.adaptive << endl;
    cout << "------------------------------------------------------------------------" << endl;
    cout << "Before Reranking -> MeanBeforeRecall@5: " << mean_before_recall5
         << " | MeanBeforeRecall@10: " << mean_before_recall10
         << " | MeanBeforeMAP@10: " << mean_before_map10 << endl;
    cout << "After Reranking  -> MeanAfterRecall@5 : " << mean_after_recall5
         << " | MeanAfterRecall@10 : " << mean_after_recall10
         << " | MeanAfterMAP@10 : " << mean_after_map10 << endl;
    if (i_count > 0) {
        cout << "  Illumination (i_*): Before mAP@10 = " << (i_ap10_before / i_count)
             << " -> After mAP@10 = " << (i_ap10_after / i_count) << endl;
    }
    if (v_count > 0) {
        cout << "  Viewpoint    (v_*): Before mAP@10 = " << (v_ap10_before / v_count)
             << " -> After mAP@10 = " << (v_ap10_after / v_count) << endl;
    }
    cout << "------------------------------------------------------------------------" << endl;
    cout << "Relevant Candidates in Top-" << cfg.C << ": " << relevant_in_top_c << "/" << total_relevant_pairs
         << " | Valid Homographies: " << valid_homographies << "/" << total_relevant_pairs << endl;
    cout << "ValidHomographyRate       : " << valid_homography_rate << endl;
    cout << "AccurateHomographyRate5px : " << accurate_homography_rate_5px << endl;
    cout << "MeanCornerErrorPx         : "
         << (has_mean_corner_error ? (to_string(mean_corner_error_px) + " px") : "NA") << endl;
    cout << "------------------------------------------------------------------------" << endl;
    cout << "Avg T_candidates : " << avg_candidates_ms << " ms/query" << endl;
    cout << "Avg T_verify     : " << avg_verify_ms << " ms/query" << endl;
    cout << "Avg Total Time   : " << avg_total_ms << " ms/query" << endl;
    cout << "========================================================================\n" << endl;

    // write output file (-o)
    if (!cfg.output_file.empty()) {
        ofstream out(cfg.output_file);
        if (!out.is_open()) {
            cerr << "Error: Could not open output file: " << cfg.output_file << endl;
            return 1;
        }

        out << "Method: " << method_to_string(cfg.method) << "\n";
        out << "EvalSet: " << cfg.eval_set << "\n";
        out << "Parameters: C=" << cfg.C
            << " rho=" << cfg.rho
            << " tau=" << cfg.tau
            << " T_max=" << cfg.T_max
            << " p=" << cfg.p
            << " adaptive=" << cfg.adaptive << "\n\n";

        for (size_t q = 0; q < num_queries; ++q) {
            const auto& query_entry = db.query_images[q];
            string query_seq = extract_sequence_name(query_entry.id);
            out << "Query: " << query_entry.id << "\n";

            // before reranking (top-10)
            out << "Before:\n";
            int limit_b = min(10, static_cast<int>(before_lists[q].size()));
            for (int r = 0; r < limit_b; r++) {
                const auto& vc = before_lists[q][r];
                out << "  Rank " << (r + 1) << ": " << vc.image_id
                    << " | Dist: " << fixed << setprecision(4) << vc.bovw_distance << "\n";
            }

            // after reranking (top-10)
            out << "After:\n";
            int limit_a = min(10, static_cast<int>(reranked_lists[q].size()));
            for (int r = 0; r < limit_a; r++) {
                const auto& vc = reranked_lists[q][r];
                out << "  Rank " << (r+1) << ": " << vc.image_id
                    << " | InitialRank: " << vc.initial_rank
                    << " | Matches: " << vc.num_matches
                    << " | Inliers: " << vc.num_inliers
                    << " | MedianErr: ";
                if (vc.valid_homography && isfinite(vc.median_error)) {
                    out << fixed << setprecision(4) << vc.median_error;
                } else {
                    out << "NA";
                }
                if (vc.has_corner_error) {
                    out << " | CornerErr: " << fixed << setprecision(4) << vc.corner_error << "px";
                }
                out << "\n";
            }

            vector<int> rb, ra;
            for (const auto& vc : before_lists[q]) rb.push_back(vc.db_index);
            for (const auto& vc : reranked_lists[q]) ra.push_back(vc.db_index);

            out << fixed << setprecision(4)
                << "QueryMetrics: Before_Recall@5=" << compute_query_recall_at_k(query_seq, db.database_images, rb, 5)
                << " Before_Recall@10=" << compute_query_recall_at_k(query_seq, db.database_images, rb, 10)
                << " Before_AP@10=" << compute_query_ap_at_10(query_seq, db.database_images, rb)
                << " | After_Recall@5=" << compute_query_recall_at_k(query_seq, db.database_images, ra, 5)
                << " After_Recall@10=" << compute_query_recall_at_k(query_seq, db.database_images, ra, 10)
                << " After_AP@10=" << compute_query_ap_at_10(query_seq, db.database_images, ra)
                << " | T_verify=" << query_verify_ms[q] << "ms\n\n";
        }

        out << "==================== Summary Metrics ====================\n";
        out << fixed << setprecision(4);
        out << "MeanBeforeRecall@5: " << mean_before_recall5 << "\n";
        out << "MeanBeforeRecall@10: " << mean_before_recall10 << "\n";
        out << "MeanBeforeMAP@10: " << mean_before_map10 << "\n";
        out << "MeanAfterRecall@5: " << mean_after_recall5 << "\n";
        out << "MeanAfterRecall@10: " << mean_after_recall10 << "\n";
        out << "MeanAfterMAP@10: " << mean_after_map10 << "\n";
        out << "ValidHomographyRate: " << valid_homography_rate << "\n";
        out << "AccurateHomographyRate5px: " << accurate_homography_rate_5px << "\n";
        if (has_mean_corner_error) {
            out << "MeanCornerErrorPx: " << mean_corner_error_px << "\n";
        } else {
            out << "MeanCornerErrorPx: NA\n";
        }
        out << "Avg_T_candidates_ms: " << avg_candidates_ms << "\n";
        out << "Avg_T_verify_ms: " << avg_verify_ms << "\n";
        out << "Avg_Total_Time_ms: " << avg_total_ms << "\n";

        out.close();
        cout << "Results successfully saved to " << cfg.output_file << endl;
    }

    return 0;
}