#ifndef PREPARE_DATA_HPP
#define PREPARE_DATA_HPP

#include "RawDataset.hpp"
#include "DataSplitter.hpp"
#include "DatasetMetadata.hpp"

#include <string>

struct PrepareDataConfig {
    std::string input_path;
    std::string output_directory = "data/processed";
    std::string target_column;

    TaskType task_type = TaskType::Classification;

    RawCsvConfig csv;
    TypeInferenceConfig inference;
    SplitConfig split;
};

void prepare_data(const PrepareDataConfig& config);

#endif