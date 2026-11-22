#ifndef DATASET_METADATA_HPP
#define DATASET_METADATA_HPP

#include "RawDataset.hpp"

#include <string>

enum class TaskType {
    Classification,
    Regression
};

struct DatasetMetadata {
    std::string target_column;
    TaskType task_type = TaskType::Classification;
};

void save_dataset_schema(
    const RawDataset& dataset,
    const DatasetMetadata& metadata,
    const std::string& path
);

DatasetMetadata load_dataset_schema(
    RawDataset& dataset,
    const std::string& path
);

#endif