#ifndef DATASET_STATISTICS_HPP
#define DATASET_STATISTICS_HPP

#include "RawDataset.hpp"

#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <vector>

struct ColumnStatistics {
    std::string name;
    RawFeatureType type = RawFeatureType::Categorical;

    std::size_t missing_count = 0;
    std::size_t non_missing_count = 0;
    std::size_t unique_count = 0;
};

struct NumericTargetStatistics {
    std::size_t count = 0;

    double minimum = 0.0;
    double maximum = 0.0;
    double mean = 0.0;
    double standard_deviation = 0.0;
};

struct DatasetStatistics {
    std::size_t row_count = 0;
    std::size_t column_count = 0;

    std::size_t total_missing = 0;

    std::vector<ColumnStatistics> columns;

    std::map<std::string, std::size_t> target_distribution;

    std::optional<NumericTargetStatistics> numeric_target;
};

DatasetStatistics calculate_dataset_statistics(
    const RawDataset& dataset,
    const std::string& target_column
);

void save_dataset_statistics(
    const DatasetStatistics& train,
    const DatasetStatistics& test,
    const std::string& path
);

#endif