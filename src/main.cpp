#include <iostream>
#include "image_search/config.hpp"
#include "image_search/split_reader.hpp"
#include "image_search/vocabulary.hpp"
#include "image_search/dataset_vectorizer.hpp"
#include "image_search/exact_search.hpp"


using namespace std;

int main(int argc, char* argv[]) {
    image_search::Config cfg = image_search::Config::parse_args(argc, argv);
    cfg.print();

    if (!cfg.split_file.empty()) {
        image_search::DatasetSplit split = image_search::SplitReader::read_split_file(cfg.split_file);

        // train custom Vocabulary
        image_search::VocabularyManager vocab;
        vocab.train(cfg, split);

        // build Vector Database
        image_search::SIFTExtractor extractor;
        image_search::VectorDatabase db = image_search::DatasetVectorizer::build_database(cfg, split, extractor, vocab);
        
        // Exact Nearest Neighbor Search
        cout << "Running Exact k-NN Search for all queries..." << endl;
        
        auto start_time=chrono::high_resolution_clock::now();
        auto exact_results=image_search::ExactSearch::search_all(db, 10);
        auto end_time=chrono::high_resolution_clock::now();

        double total_ms=chrono::duration<double, milli>(end_time - start_time).count();
        double avg_query_ms=db.query_images.empty() ? 0.0 : total_ms / db.query_images.size();

        float map10 = image_search::ExactSearch::compute_map10(db, exact_results);

        cout<<"Exact Search complete!"<<endl;
        cout<<"mAP@10: "<<map10<<endl;
        cout<<"Average Query Time: "<<avg_query_ms<<" ms/query"<<endl;

        // save results in output.txt
        image_search::ExactSearch::write_output_file(cfg.output_file, db, exact_results, map10, avg_query_ms);
        cout<<"Results successfully saved to "<<cfg.output_file<<endl;
    }

    return 0;
}