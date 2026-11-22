#include "DataSplitter.hpp"

#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <numeric>
#include <random>
#include <map>
#include <utility>

DataSplitter::DataSplitter(SplitConfig config)
    : config_(config)
{
    if (!std::isfinite(config_.test_size) ||
        config_.test_size <= 0.0 ||
        config_.test_size >= 1.0) {
        throw std::invalid_argument(
            "DataSplitter: test_size must be between 0 and 1"
        );
    }
}
//
std::vector<std::size_t> DataSplitter::shuffled_indices(
    std::size_t count,
    std::uint32_t seed
) const {
    std::vector<std::size_t> indices(count);

    std::iota(indices.begin(), indices.end(), 0);

    std::mt19937 generator(seed);

    std::shuffle(indices.begin(), indices.end(), generator);

    return indices;
}
//
DatasetSplit DataSplitter::split(
    const RawDataset& dataset,
    const std::string& target_column
) const {
    dataset.validate();

    const std::size_t row_count = dataset.row_count();

    if (row_count < 2) {
        throw std::invalid_argument(
            "DataSplitter: dataset must contain at least two rows"
        );
    }

    const std::size_t target_index = dataset.column_index(target_column);

    std::vector<std::size_t> train_indices;
    std::vector<std::size_t> test_indices;

    if (config_.stratify) {
        std::map<std::string, std::vector<std::size_t>> class_indices;

        for (std::size_t i = 0; i < row_count; ++i) {
            const auto& target = dataset.rows[i][target_index];

            if (!target.has_value()) {
                throw std::invalid_argument(
                    "DataSplitter: missing target value"
                );
            }

            class_indices[target.value()].push_back(i);
        }

        std::uint32_t seed = config_.random_state;

        for (const auto& [class_name, indices] : class_indices) {
            const std::size_t class_size = indices.size();

            if (class_size < 2) {
                throw std::invalid_argument(
                    "DataSplitter: class has fewer than two samples: "
                    + class_name
                );
            }

            std::size_t test_count = static_cast<std::size_t>(
                std::round(class_size * config_.test_size)
            );

            test_count = std::max<std::size_t>(1, test_count);
            test_count = std::min(test_count, class_size - 1);

            std::vector<std::size_t> order =
                shuffled_indices(class_size, seed++);

            for (std::size_t j = 0; j < class_size; ++j) {
                const std::size_t original_index = indices[order[j]];

                if (j < test_count) {
                    test_indices.push_back(original_index);
                } else {
                    train_indices.push_back(original_index);
                }
            }
        }
    } else {
        for (std::size_t i = 0; i < row_count; ++i) {
            if (!dataset.rows[i][target_index].has_value()) {
                throw std::invalid_argument(
                    "DataSplitter: missing target value"
                );
            }
        }

        std::vector<std::size_t> order =
            shuffled_indices(row_count, config_.random_state);

        std::size_t test_count = static_cast<std::size_t>(
            std::round(row_count * config_.test_size)
        );

        test_count = std::max<std::size_t>(1, test_count);
        test_count = std::min(test_count, row_count - 1);

        test_indices.assign(order.begin(), order.begin() + test_count);

        train_indices.assign(order.begin() + test_count, order.end());
    }

    DatasetSplit result;

    result.train.columns = dataset.columns;
    result.test.columns = dataset.columns;

    for (std::size_t index : train_indices) {
        result.train.rows.push_back(dataset.rows[index]);
    }

    for (std::size_t index : test_indices) {
        result.test.rows.push_back(dataset.rows[index]);
    }

    result.train.validate();
    result.test.validate();

    return result;
}
//
