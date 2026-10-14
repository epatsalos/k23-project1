#pragma once

#include <string>
#include <vector>

namespace image_search {

struct DatasetSplit {
    std::vector<std::string> train_sequences;
    std::vector<std::string> val_sequences;
    std::vector<std::string> test_sequences;

    // Επιστρέφει τις ακολουθίες του επιλεγμένου συνόλου ("validation" ή "test")
    const std::vector<std::string>& get_eval_sequences(const std::string& eval_set) const;
};

class SplitReader {
public:
    static DatasetSplit read_split_file(const std::string& filepath);
};

} // namespace image_search