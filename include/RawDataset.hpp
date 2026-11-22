#ifndef RAW_DATASET_HPP
#define RAW_DATASET_HPP

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

enum class RawFeatureType {
    Numeric,
    Categorical
};

struct RawColumn {
    std::string name;
    RawFeatureType type = RawFeatureType::Categorical;
};

struct RawDataset {
    std::vector<RawColumn> columns;
    std::vector<std::vector<std::optional<std::string>>> rows;

    std::size_t row_count() const noexcept {
        return rows.size();
    }

    std::size_t column_count() const noexcept {
        return columns.size();
    }

    std::size_t column_index(const std::string& name) const;

    void validate() const;
};

struct RawCsvConfig {
    bool has_header = true;
    char delimiter = ',';
    std::string missing_value = "?";
    std::string generated_column_prefix = "A";
};

struct TypeInferenceConfig {
    std::size_t max_categorical_unique = 10;
    double max_categorical_ratio = 0.05;
};

RawDataset load_raw_csv(
    const std::string& path,
    const RawCsvConfig& config = {}
);

void infer_column_types(
    RawDataset& dataset,
    const std::string& excluded_column,
    const TypeInferenceConfig& config = {}
);

void save_raw_csv(
    const RawDataset& dataset,
    const std::string& path
);

void save_raw_schema(
    const RawDataset& dataset,
    const std::string& path
);

void load_raw_schema(
    RawDataset& dataset,
    const std::string& path
);

#endif