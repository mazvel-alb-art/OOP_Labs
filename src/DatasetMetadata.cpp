#include "DatasetMetadata.hpp"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

void save_dataset_schema(
    const RawDataset& dataset,
    const DatasetMetadata& metadata,
    const std::string& path
) {
    dataset.validate();

    if (metadata.target_column.empty()) {
        throw std::invalid_argument(
            "DatasetMetadata: target column is empty"
        );
    }

    const std::size_t target_index =
        dataset.column_index(metadata.target_column);

    const RawFeatureType expected_target_type =
        metadata.task_type == TaskType::Classification
            ? RawFeatureType::Categorical
            : RawFeatureType::Numeric;

    if (dataset.columns[target_index].type != expected_target_type) {
        throw std::invalid_argument(
            "DatasetMetadata: target type does not match task type"
        );
    }

    using json = nlohmann::json;

    json schema;

    schema["task_type"] =
        metadata.task_type == TaskType::Classification
            ? "classification"
            : "regression";

    schema["target_column"] = metadata.target_column;

    schema["columns"] = json::array();

    for (const auto& column : dataset.columns) {
        schema["columns"].push_back({
            {"name", column.name},
            {"type",
                column.type == RawFeatureType::Numeric
                    ? "numeric"
                    : "categorical"}
        });
    }

    std::ofstream file(path);

    if (!file.is_open()) {
        throw std::runtime_error(
            "DatasetMetadata: cannot create file: " + path
        );
    }

    file << schema.dump(4) << '\n';

    if (!file) {
        throw std::runtime_error(
            "DatasetMetadata: error while writing file: " + path
        );
    }
}

DatasetMetadata load_dataset_schema(
    RawDataset& dataset,
    const std::string& path
) {
    dataset.validate();

    std::ifstream file(path);

    if (!file.is_open()) {
        throw std::runtime_error(
            "DatasetMetadata: cannot open file: " + path
        );
    }

    using json = nlohmann::json;

    json schema;

    try {
        file >> schema;
    } catch (const json::exception& error) {
        throw std::runtime_error(
            "DatasetMetadata: invalid JSON: " +
            std::string(error.what())
        );
    }

    if (!schema.is_object() ||
        !schema.contains("task_type") ||
        !schema["task_type"].is_string() ||
        !schema.contains("target_column") ||
        !schema["target_column"].is_string() ||
        !schema.contains("columns") ||
        !schema["columns"].is_array()) {
        throw std::runtime_error(
            "DatasetMetadata: invalid schema structure"
        );
    }

    DatasetMetadata metadata;

    const std::string task =
        schema["task_type"].get<std::string>();

    if (task == "classification") {
        metadata.task_type = TaskType::Classification;
    } else if (task == "regression") {
        metadata.task_type = TaskType::Regression;
    } else {
        throw std::runtime_error(
            "DatasetMetadata: unknown task type: " + task
        );
    }

    metadata.target_column =
        schema["target_column"].get<std::string>();

    const json& columns = schema["columns"];

    if (columns.size() != dataset.column_count()) {
        throw std::runtime_error(
            "DatasetMetadata: column count mismatch"
        );
    }

    std::vector<RawFeatureType> restored_types;
    restored_types.reserve(columns.size());

    for (std::size_t j = 0; j < columns.size(); ++j) {
        const json& column = columns[j];

        if (!column.is_object() ||
            !column.contains("name") ||
            !column["name"].is_string() ||
            !column.contains("type") ||
            !column["type"].is_string()) {
            throw std::runtime_error(
                "DatasetMetadata: invalid column description"
            );
        }

        const std::string name =
            column["name"].get<std::string>();

        if (name != dataset.columns[j].name) {
            throw std::runtime_error(
                "DatasetMetadata: column name mismatch at index " +
                std::to_string(j)
            );
        }

        const std::string type =
            column["type"].get<std::string>();

        if (type == "numeric") {
            restored_types.push_back(
                RawFeatureType::Numeric
            );
        } else if (type == "categorical") {
            restored_types.push_back(
                RawFeatureType::Categorical
            );
        } else {
            throw std::runtime_error(
                "DatasetMetadata: unknown column type: " + type
            );
        }
    }

    if (metadata.target_column.empty()) {
        throw std::runtime_error(
            "DatasetMetadata: target column is empty"
        );
    }

    const std::size_t target_index =
        dataset.column_index(metadata.target_column);

    const RawFeatureType expected_target_type =
        metadata.task_type == TaskType::Classification
            ? RawFeatureType::Categorical
            : RawFeatureType::Numeric;

    if (restored_types[target_index] != expected_target_type) {
        throw std::runtime_error(
            "DatasetMetadata: target type does not match task type"
        );
    }

    for (std::size_t j = 0; j < restored_types.size(); ++j) {
        dataset.columns[j].type = restored_types[j];
    }

    return metadata;
}