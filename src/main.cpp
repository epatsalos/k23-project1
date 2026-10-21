#include <iostream>
#include "image_search/config.hpp"
#include "image_search/split_reader.hpp"
#include "image_search/vocabulary.hpp"

using namespace std;

int main(int argc, char* argv[]) {
    image_search::Config cfg = image_search::Config::parse_args(argc, argv);
    cfg.print();

    if (!cfg.split_file.empty()) {
        image_search::DatasetSplit split = image_search::SplitReader::read_split_file(cfg.split_file);

        // train custom Vocabulary
        image_search::VocabularyManager vocab;
        vocab.train(cfg, split);
    }

    return 0;
}