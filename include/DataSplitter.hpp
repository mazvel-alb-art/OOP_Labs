#ifndef DATA_SPLITTER_HPP
#define DATA_SPLITTER_HPP

#include "RawDataset.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct SplitConfig {
    double test_size = 0.2;
    std::uint32_t random_state = 42;
    bool stratify = true;
};

struct DatasetSplit {
    RawDataset train;
    RawDataset test;
};

class DataSplitter {
public:
    explicit DataSplitter(SplitConfig config = {});

    DatasetSplit split(
        const RawDataset& dataset,
        const std::string& target_column
    ) const;

private:
    SplitConfig config_;

    std::vector<std::size_t> shuffled_indices(
        std::size_t count,
        std::uint32_t seed
    ) const;
};

#endif