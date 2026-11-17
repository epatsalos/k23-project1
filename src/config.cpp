#include <cstring>
#include <cstdlib>
#include "image_search/config.hpp"


using namespace std;

namespace image_search {

Config Config::parse_args(int argc, char* argv[]) {
    Config cfg;

    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];

        // common parameters
        if (arg == "-hp" && i+1 < argc) {
            cfg.hp_path = argv[++i];
        } else if (arg == "-mir" && i+1 < argc) {
            cfg.mir_path = argv[++i];
        } else if (arg == "-split" && i+1 < argc) {
            cfg.split_file = argv[++i];
        } else if (arg == "-vocab" && i+1 < argc) {
            cfg.vocab_size = atoi(argv[++i]);
        } else if (arg == "-S" && i+1 < argc) {
            cfg.S = atoi(argv[++i]);
        } else if (arg == "-D" && i+1 < argc) {
            cfg.D = atoi(argv[++i]);
        } else if (arg == "-set" && i+1 < argc) {
            cfg.eval_set = argv[++i];
        } else if (arg == "-o" && i+1 < argc) {
            cfg.output_file = argv[++i];
        } else if (arg == "-seed" && i+1 < argc) {
            cfg.seed = atoi(argv[++i]);
        } else if (arg == "-cache") {
            cfg.use_cache = true;
        }
        // search method
        else if (arg == "-exact") {
            cfg.method = SearchMethod::EXACT;
        } else if (arg == "-lsh") {
            cfg.method = SearchMethod::LSH;
        } else if (arg == "-hypercube") {
            cfg.method = SearchMethod::HYPERCUBE;
        } else if (arg == "-ivfflat") {
            cfg.method = SearchMethod::IVFFLAT;
        } else if (arg == "-ivfpq") {
            cfg.method = SearchMethod::IVFPQ;
        }
        // LSH parameters
        else if (arg == "-k" && i+1 < argc) {
            cfg.lsh_k = atoi(argv[++i]);
        } else if (arg == "-L" && i+1 < argc) {
            cfg.lsh_L = atoi(argv[++i]);
        } else if (arg == "-w" && i+1 < argc) {
            // using -w in both LSH and Hypercube
            double val = atof(argv[++i]);
            cfg.lsh_w = val;
            cfg.hypercube_w = val;
        }
        // Hypercube parameters
        else if (arg == "-kproj" && i+1 < argc) {
            cfg.hypercube_kproj = atoi(argv[++i]);
        } else if (arg == "-M" && i+1 < argc) {
            int val = atoi(argv[++i]);
            cfg.hypercube_M = val;
            cfg.ivfpq_M = val;
        } else if (arg == "-probes" && i+1 < argc) {
            cfg.hypercube_probes = atoi(argv[++i]);
        }
        // IVF parameters (Flat and PQ)
        else if (arg == "-kclusters" && i+1 < argc) {
            int val = atoi(argv[++i]);
            cfg.ivfflat_kclusters = val;
            cfg.ivfpq_kclusters = val;
        } else if (arg == "-nprobe" && i+1 < argc) {
            int val = atoi(argv[++i]);
            cfg.ivfflat_nprobe = val;
            cfg.ivfpq_nprobe = val;
        } else if (arg == "-nbits" && i+1 < argc) {
            cfg.ivfpq_nbits = atoi(argv[++i]);
        }
        // Assignment 2: Geometric verification & RANSAC parameters
        else if (arg == "-C" && i+1 < argc) {
            cfg.C = atoi(argv[++i]);
        } else if (arg == "-rho" && i+1 < argc) {
            cfg.rho = atof(argv[++i]);
        } else if (arg == "-tau" && i+1 < argc) {
            cfg.tau = atof(argv[++i]);
        } else if (arg == "-T" && i+1 < argc) {
            cfg.T_max = atoi(argv[++i]);
        } else if (arg == "-p" && i+1 < argc) {
            cfg.p = atof(argv[++i]);
        } else if (arg == "-adaptive" && i+1 < argc) {
            cfg.adaptive = atoi(argv[++i]);
        }
    }

    return cfg;
}

void Config::print() const {
    cout << "--- Configuration ---" << endl;
    cout << "HPatches Path: " << hp_path << endl;
    cout << "MIRFlickr Path: " << mir_path << endl;
    cout << "Split File: " << split_file << endl;
    cout << "Output File: " << output_file << endl;
    cout << "Eval Set: " << eval_set << endl;
    cout << "Vocab Size (K): " << vocab_size << endl;
    cout << "Max SIFT (S): " << S << endl;
    cout << "MIRFlickr Images (D): " << D << endl;
    cout << "Seed: " << seed << endl;
    cout << "Cache Enabled: " << (use_cache ? "YES" : "NO") << endl;
    cout << "Candidates (C): " << C << endl;
    cout << "Lowe Ratio (rho): " << rho << endl;
    cout << "RANSAC Tau: " << tau << endl;
    cout << "RANSAC T_max: " << T_max << endl;
    cout << "RANSAC p: " << p << endl;
    cout << "RANSAC Adaptive: " << adaptive << endl;
    cout << "---------------------" << endl;
}

} // image_search namespace