#include <iostream>
#include <chrono>
#include <filesystem>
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


using namespace std;
namespace fs=std::filesystem;

int main(int argc, char* argv[]) {
    // parse command line arguments
    image_search::Config cfg = image_search::Config::parse_args(argc, argv);
    cfg.print();

    if (cfg.split_file.empty()) {
        cerr<<"Error: Split file not specified."<<endl;
        return 1;
    }

    image_search::DatasetSplit split = image_search::SplitReader::read_split_file(cfg.split_file);

    image_search::VocabularyManager vocab;
    image_search::VectorDatabase db;

    // construct cache filename based on config parameters
    string cache_dir = "cache";
    string db_cache_file = cache_dir + "/db_" + cfg.eval_set + "_K" + to_string(cfg.vocab_size) 
                         + "_S" + to_string(cfg.S) + "_D" + to_string(cfg.D) 
                         + "_seed" + to_string(cfg.seed) + ".bin";

    bool loaded_from_cache = false;

    // check if -cache flag is set and cache file exists
    if (cfg.use_cache && fs::exists(db_cache_file)) {
        cout << "Loading vector database from cache: " << db_cache_file << "..." << endl;
        if (db.load_from_cache(db_cache_file)) {
            loaded_from_cache = true;
            cout << "Successfully loaded " << db.database_images.size() << " DB vectors and " 
                 << db.query_images.size() << " Query vectors from cache!" << endl;
        }
    }

    // build if cache loading failed or -cache wasn't passed
    if (!loaded_from_cache) {
        vocab.train(cfg, split);
        image_search::SIFTExtractor extractor;
        db = image_search::DatasetVectorizer::build_database(cfg, split, extractor, vocab);

        if (cfg.use_cache) {
            fs::create_directories(cache_dir);
            if (db.save_to_cache(db_cache_file)) {
                cout << "Saved vector database to cache: " << db_cache_file << endl;
            }
        }
    }

    // compute exact search ground truth baseline for recall metrics
    cout << "Calculating Exact Search Ground Truth..." << endl;
    vector<vector<image_search::SearchResult>> ground_truth = image_search::ExactSearch::search_all(db, 10);

    // route execution based on configured search method
    vector<vector<image_search::SearchResult>> search_results;
    double total_ms = 0.0;

    if (cfg.method == image_search::SearchMethod::EXACT) {
        cout << "Running Exact k-NN Search for all queries..." << endl;
        
        auto start_time = chrono::high_resolution_clock::now();
        search_results = ground_truth;
        auto end_time = chrono::high_resolution_clock::now();

        total_ms = chrono::duration<double, milli>(end_time - start_time).count();

    } else if (cfg.method == image_search::SearchMethod::LSH) {
        cout << "Building LSH Index (k=" << cfg.lsh_k << ", L=" << cfg.lsh_L 
             << ", w=" << cfg.lsh_w << ")..." << endl;
        
        int vector_dim = cfg.vocab_size;
        image_search::LSHSearch lsh(cfg.lsh_k, cfg.lsh_L, cfg.lsh_w, vector_dim, cfg.seed);
        lsh.build_index(db.database_images);

        cout << "Running LSH Search for all queries..." << endl;
        
        auto start_time = chrono::high_resolution_clock::now();
        search_results = lsh.search_all(db, 10);
        auto end_time = chrono::high_resolution_clock::now();

        total_ms = chrono::duration<double, milli>(end_time - start_time).count();
    } else if (cfg.method == image_search::SearchMethod::HYPERCUBE) {
    cout << "Building Hypercube Index (kproj=" << cfg.hypercube_kproj 
         << ", w=" << cfg.hypercube_w << ", M=" << cfg.hypercube_M 
         << ", probes=" << cfg.hypercube_probes << ")..." << endl;

    int vector_dim = cfg.vocab_size;
    image_search::HypercubeSearch cube(
        cfg.hypercube_kproj, cfg.hypercube_w, cfg.hypercube_M, 
        cfg.hypercube_probes, vector_dim, cfg.seed
    );
    cube.build_index(db.database_images);

    cout << "Running Hypercube Search for all queries..." << endl;
    auto start_time = chrono::high_resolution_clock::now();
    search_results = cube.search_all(db, 10);
    auto end_time = chrono::high_resolution_clock::now();

    total_ms = chrono::duration<double, milli>(end_time - start_time).count();
    
    } else if (cfg.method == image_search::SearchMethod::IVFFLAT) {
    cout << "Building IVFFlat Index (kclusters=" << cfg.ivfflat_kclusters 
         << ", nprobe=" << cfg.ivfflat_nprobe << ")..." << endl;

    int vector_dim = cfg.vocab_size;
    image_search::IVFFlatSearch ivfflat(
        cfg.ivfflat_kclusters, cfg.ivfflat_nprobe, vector_dim, cfg.seed
    );
    ivfflat.build_index(db.database_images);

    cout << "Running IVFFlat Search for all queries..." << endl;
    auto start_time = chrono::high_resolution_clock::now();
    search_results = ivfflat.search_all(db, 10);
    auto end_time = chrono::high_resolution_clock::now();

    total_ms = chrono::duration<double, milli>(end_time - start_time).count();

    } else if (cfg.method == image_search::SearchMethod::IVFPQ) {
    int k_sub = 1 << cfg.ivfpq_nbits; // 2^nbits (π.χ. 2^8 = 256)

    cout << "Building IVFPQ Index (kclusters=" << cfg.ivfflat_kclusters 
         << ", nprobe=" << cfg.ivfflat_nprobe << ", M=" << cfg.ivfpq_M 
         << ", nbits=" << cfg.ivfpq_nbits << " -> k_sub=" << k_sub << ")..." << endl;

    int vector_dim = cfg.vocab_size;
    image_search::IVFPQSearch ivfpq(
        cfg.ivfflat_kclusters, cfg.ivfflat_nprobe, cfg.ivfpq_M, 
        k_sub, vector_dim, cfg.seed
    );
    ivfpq.build_index(db.database_images);

    cout << "Running IVFPQ Search for all queries..." << endl;
    auto start_time = chrono::high_resolution_clock::now();
    search_results = ivfpq.search_all(db, 10);
    auto end_time = chrono::high_resolution_clock::now();

    total_ms = chrono::duration<double, milli>(end_time - start_time).count();
}

    // evaluate mAP@10 and save formatted output
    double avg_query_ms = db.query_images.empty() ? 0.0 : total_ms / db.query_images.size();
    float map10 = image_search::ExactSearch::compute_map10(db, search_results);

    cout << "Search complete!" << endl;
    cout << "mAP@10: " << map10 << endl;
    cout << "Average Query Time: " << avg_query_ms << " ms/query" << endl;

    // print detailed recall and sequence breakdown metrics
    image_search::ExactSearch::print_detailed_metrics(db, ground_truth, search_results);

    image_search::ExactSearch::write_output_file(cfg.output_file, db, search_results, map10, avg_query_ms);
    cout << "Results successfully saved to " << cfg.output_file << endl;

    return 0;
}
