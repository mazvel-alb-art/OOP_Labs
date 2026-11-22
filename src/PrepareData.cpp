#include "PrepareData.hpp"
#include "DatasetStatistics.hpp"

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

void prepare_data(const PrepareDataConfig& config) {
    if (config.input_path.empty()) {
        throw std::invalid_argument(
            "prepare_data: input path is empty"
        );
    }

    if (config.target_column.empty()) {
        throw std::invalid_argument(
            "prepare_data: target column is empty"
        );
    }

    RawDataset dataset = load_raw_csv(
        config.input_path,
        config.csv
    );

    const std::size_t target_index = dataset.column_index(config.target_column);
    if (config.task_type == TaskType::Classification) dataset.columns[target_index].type=RawFeatureType::Categorical;
    else dataset.columns[target_index].type=RawFeatureType::Numeric;
    infer_column_types(dataset, config.target_column, config.inference);
    dataset.columns[target_index].type = config.task_type == TaskType::Classification ? RawFeatureType::Categorical : RawFeatureType::Numeric;

    SplitConfig split_config = config.split;

    if (config.task_type == TaskType::Regression) {
        split_config.stratify = false;
    }

    DataSplitter splitter(split_config);

    DatasetSplit result = splitter.split(
        dataset,
        config.target_column
    );

    result.train.columns = dataset.columns;
    result.test.columns = dataset.columns;

    if (config.task_type == TaskType::Classification) {
        result.train.columns[target_index].type =
            RawFeatureType::Categorical;
    } else {
        result.train.columns[target_index].type =
            RawFeatureType::Numeric;
    }

    result.test.columns = result.train.columns;
    const DatasetStatistics train_stats =
    calculate_dataset_statistics(
        result.train,
        config.target_column
    );

    const DatasetStatistics test_stats =
    calculate_dataset_statistics(
        result.test,
        config.target_column
    );

    std::filesystem::create_directories(
        config.output_directory
    );

    const std::filesystem::path output_dir(
        config.output_directory
    );

    save_raw_csv(
        result.train,
        (output_dir / "train.csv").string()
    );

    save_raw_csv(
        result.test,
        (output_dir / "test.csv").string()
    );

    save_dataset_schema(
        result.train,
        DatasetMetadata{config.target_column, config.task_type},
        (output_dir / "schema.json").string()
    );
    save_dataset_statistics(
        train_stats,
        test_stats,
    (output_dir / "statistics.json").string()
    );

    std::cout
        << "Data preparation completed.\n"
        << "Task: "
        << (config.task_type == TaskType::Classification
                ? "classification"
                : "regression")
        << '\n'
        << "Train rows: " << result.train.row_count() << '\n'
        << "Test rows: " << result.test.row_count() << '\n'
        << "Columns: " << result.train.column_count() << '\n'
        << "Output: " << output_dir.string() << '\n';
}
