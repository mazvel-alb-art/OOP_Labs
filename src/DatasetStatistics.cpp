#include "DatasetStatistics.hpp"

#include <nlohmann/json.hpp>

#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <algorithm>
#include <cmath>
#include <exception>

DatasetStatistics calculate_dataset_statistics(
    const RawDataset& dataset,
    const std::string& target_column
) {
    dataset.validate();

    const std::size_t target_index =
        dataset.column_index(target_column);

    const bool numeric_target =
        dataset.columns[target_index].type ==
        RawFeatureType::Numeric;

    DatasetStatistics statistics;

    statistics.row_count = dataset.row_count();
    statistics.column_count = dataset.column_count();

    statistics.columns.reserve(dataset.column_count());

    std::size_t numeric_count = 0;

    double numeric_mean = 0.0;
    double numeric_m2 = 0.0;
    double numeric_minimum = 0.0;
    double numeric_maximum = 0.0;

    for (std::size_t j = 0; j < dataset.column_count(); ++j) {
        ColumnStatistics column_stats;

        column_stats.name = dataset.columns[j].name;
        column_stats.type = dataset.columns[j].type;

        std::set<std::string> unique_values;

        for (const auto& row : dataset.rows) {
            const auto& cell = row[j];

            if (!cell.has_value()) {
                ++column_stats.missing_count;
                ++statistics.total_missing;
                continue;
            }

            ++column_stats.non_missing_count;

            unique_values.insert(cell.value());

            if (j != target_index) {
                continue;
            }

            if (!numeric_target) {
                ++statistics.target_distribution[cell.value()];
                continue;
            }

            std::size_t parsed_length = 0;
            double value = 0.0;

            try {
                value = std::stod(
                    cell.value(),
                    &parsed_length
                );
            } catch (const std::exception&) {
                throw std::runtime_error(
                    "DatasetStatistics: invalid numeric target: " +
                    cell.value()
                );
            }

            if (parsed_length != cell.value().size() ||
                !std::isfinite(value)) {
                throw std::runtime_error(
                    "DatasetStatistics: invalid numeric target: " +
                    cell.value()
                );
            }

            if (numeric_count == 0) {
                numeric_minimum = value;
                numeric_maximum = value;
            } else {
                numeric_minimum =
                    std::min(numeric_minimum, value);

                numeric_maximum =
                    std::max(numeric_maximum, value);
            }

            ++numeric_count;

            const double delta =
                value - numeric_mean;

            numeric_mean +=
                delta / static_cast<double>(numeric_count);

            const double delta2 =
                value - numeric_mean;

            numeric_m2 += delta * delta2;
        }

        column_stats.unique_count = unique_values.size();

        statistics.columns.push_back(
            std::move(column_stats)
        );
    }

    if (numeric_target) {
        if (numeric_count == 0) {
            throw std::runtime_error(
                "DatasetStatistics: numeric target has no values"
            );
        }

        NumericTargetStatistics target_stats;

        target_stats.count = numeric_count;
        target_stats.minimum = numeric_minimum;
        target_stats.maximum = numeric_maximum;
        target_stats.mean = numeric_mean;

        target_stats.standard_deviation = std::sqrt(
            numeric_m2 / static_cast<double>(numeric_count)
        );

        if (!std::isfinite(target_stats.mean) ||
            !std::isfinite(target_stats.standard_deviation)) {
            throw std::runtime_error(
                "DatasetStatistics: numeric statistics overflow"
            );
        }

        statistics.numeric_target = target_stats;
    }

    return statistics;
}
//
void save_dataset_statistics(
    const DatasetStatistics& train,
    const DatasetStatistics& test,
    const std::string& path
) {
    using json = nlohmann::json;

    auto serialize_statistics = [](const DatasetStatistics& stats) {
        json result;

        result["row_count"] = stats.row_count;
        result["column_count"] = stats.column_count;
        result["total_missing"] = stats.total_missing;

        result["columns"] = json::array();

        for (const auto& column : stats.columns) {
            json column_json;

            column_json["name"] = column.name;

            column_json["type"] =
                column.type == RawFeatureType::Numeric
                    ? "numeric"
                    : "categorical";

            column_json["missing_count"] =
                column.missing_count;

            column_json["non_missing_count"] =
                column.non_missing_count;

            column_json["unique_count"] =
                column.unique_count;

            result["columns"].push_back(column_json);
        }

        if (stats.numeric_target.has_value()) {
            const auto& target = stats.numeric_target.value();

            result["numeric_target"] = {
                {"count", target.count},
                {"minimum", target.minimum},
                {"maximum", target.maximum},
                {"mean", target.mean},
                {"standard_deviation", target.standard_deviation}
            };

            result["target_distribution"] = nullptr;
        } else {
            result["numeric_target"] = nullptr;

            result["target_distribution"] =
                stats.target_distribution;
        }

        return result;
    };

    json output;

    output["train"] = serialize_statistics(train);
    output["test"] = serialize_statistics(test);

    std::ofstream file(path);

    if (!file.is_open()) {
        throw std::runtime_error(
            "DatasetStatistics: cannot create file: " + path
        );
    }

    file << output.dump(4) << '\n';

    if (!file) {
        throw std::runtime_error(
            "DatasetStatistics: error while writing file: " + path
        );
    }
}