#include "image_search/dataset_vectorizer.hpp"
#include <iostream>
#include <filesystem>
#include <omp.h>

using namespace std;
namespace fs = std::filesystem;

namespace image_search {

VectorDatabase DatasetVectorizer::build_database(
    const Config& cfg,
    const DatasetSplit& split,
    const SIFTExtractor& extractor,
    const VocabularyManager& vocab) 
{
    VectorDatabase db;
    const auto& eval_seqs = split.get_eval_sequences(cfg.eval_set);
    
    cout<<"Vectorizing HPatches sequences (OpenMP) for eval set: " 
        << cfg.eval_set<<" ("<<eval_seqs.size()<<" sequences)..."<<endl;

    vector<ImageEntry> queries_local;
    vector<ImageEntry> db_hp_local;

    #pragma omp parallel
    {
        vector<ImageEntry> q_thread;
        vector<ImageEntry> db_thread;

        #pragma omp for schedule(dynamic)
        for (size_t i=0; i<eval_seqs.size(); i++) {
            const string& seq = eval_seqs[i];

            // image 1 = Query
            string query_path = cfg.hp_path + "/" + seq + "/1.ppm";
            auto q_sift = extractor.extract(query_path);
            if (!q_sift.empty()) {
                ImageEntry entry;
                entry.id = seq + "/1.ppm";
                entry.vec = vocab.compute_image_vector(q_sift);
                q_thread.push_back(move(entry));
            }

            // images 2-6 = Database
            for (int img_idx=2; img_idx<=6; img_idx++) {
                string db_path = cfg.hp_path + "/" + seq + "/" + to_string(img_idx) + ".ppm";
                auto db_sift = extractor.extract(db_path);
                if (!db_sift.empty()) {
                    ImageEntry entry;
                    entry.id = seq + "/" + to_string(img_idx) + ".ppm";
                    entry.vec = vocab.compute_image_vector(db_sift);
                    db_thread.push_back(move(entry));
                }
            }
        }

        #pragma omp critical
        {
            queries_local.insert(queries_local.end(), 
                                 make_move_iterator(q_thread.begin()), 
                                 make_move_iterator(q_thread.end()));
            db_hp_local.insert(db_hp_local.end(), 
                               make_move_iterator(db_thread.begin()), 
                               make_move_iterator(db_thread.end()));
        }
    }

    db.query_images = move(queries_local);
    db.database_images = move(db_hp_local);

    // MIRFlickr distractors
    if (cfg.D>0 && fs::exists(cfg.mir_path)) {
        cout<<"Vectorizing up to "<< cfg.D <<" MIRFlickr distractors (OpenMP)..."<<endl;
        
        vector<string> mir_paths;
        for (const auto& entry : fs::directory_iterator(cfg.mir_path)) {
            if ((int)mir_paths.size() >= cfg.D) break;
            if (entry.is_regular_file()) {
                mir_paths.push_back(entry.path().string());
            }
        }

        vector<ImageEntry> mir_entries;
        #pragma omp parallel
        {
            vector<ImageEntry> thread_entries;
            #pragma omp for schedule(dynamic)
            for (size_t i=0; i<mir_paths.size(); i++) {
                auto mir_sift = extractor.extract(mir_paths[i]);
                if (!mir_sift.empty()) {
                    ImageEntry entry;
                    entry.id = fs::path(mir_paths[i]).filename().string();
                    entry.vec = vocab.compute_image_vector(mir_sift);
                    thread_entries.push_back(move(entry));
                }
            }

            #pragma omp critical
            {
                mir_entries.insert(mir_entries.end(), 
                                   make_move_iterator(thread_entries.begin()), 
                                   make_move_iterator(thread_entries.end()));
            }
        }

        db.database_images.insert(db.database_images.end(), 
                                  make_move_iterator(mir_entries.begin()), 
                                  make_move_iterator(mir_entries.end()));
    }

    cout<<"Database construction complete: " 
        <<db.database_images.size()<<" DB vectors, " 
        <<db.query_images.size()<<" Query vectors."<<endl;

    return db;
}

} // namespace image_search