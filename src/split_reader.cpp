#include "image_search/split_reader.hpp"
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace std;

namespace image_search {

const vector<string>& DatasetSplit::get_eval_sequences(const string& eval_set) const {
    if (eval_set == "validation") {
        return val_sequences;
    } else if (eval_set == "test") {
        return test_sequences;
    } else {
        throw invalid_argument("Unknown evaluation set: " + eval_set);
    }
}

DatasetSplit SplitReader::read_split_file(const string& filepath) {
    DatasetSplit split;
    ifstream file(filepath);

    if (!file.is_open()) {
        cerr << "Error: Could not open split file: " << filepath << endl;
        return split;
    }

    string line;
    while (getline(file, line)) {
        if (line.empty()) continue;

        stringstream ss(line);
        string seq_name, set_type;
        ss >> seq_name >> set_type;

        if (set_type == "train") {
            split.train_sequences.push_back(seq_name);
        } else if (set_type == "validation") {
            split.val_sequences.push_back(seq_name);
        } else if (set_type == "test") {
            split.test_sequences.push_back(seq_name);
        }
    }

    file.close();

    cout << "Loaded Split File: " 
         << split.train_sequences.size() << " train, "
         << split.val_sequences.size() << " validation, "
         << split.test_sequences.size() << " test sequences." << endl;

    return split;
}

} // namespace image_search