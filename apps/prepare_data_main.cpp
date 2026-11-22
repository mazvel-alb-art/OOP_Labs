#include "PrepareData.hpp"

#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char* argv[]) {
    try {
        PrepareDataConfig config;

        for (int i = 1; i < argc; ++i) {
            const std::string argument = argv[i];

            if (argument == "--help") {
                std::cout
                    << "Usage: prepare_data [options]\n\n"
                    << "Required options:\n"
                    << "  --input PATH       Input CSV file\n"
                    << "  --target NAME      Target column name\n\n"
                    << "Optional options:\n"
                    << "  --output PATH      Output directory\n"
                    << "  --no-header        CSV has no header\n"
                    << "  --delimiter CHAR   CSV field delimiter\n"
                    << "  --missing VALUE    Missing value marker\n"
                    << "  --prefix TEXT      Generated column prefix\n"
                    << "  --test-size VALUE  Test fraction (default: 0.2)\n"
                    << "  --seed NUMBER      Random seed (default: 42)\n"
                    << "  --no-stratify      Disable stratified splitting\n"
                    << "  --max-unique N     Categorical unique threshold\n"
                    << "  --max-ratio VALUE  Categorical ratio threshold\n"
                    << "  --task TYPE        classification or regression\n";

                return EXIT_SUCCESS;
            }

            if (argument == "--task") {
                if (i + 1 >= argc) throw std::invalid_argument("missing value for --task");
                const std::string value = argv[++i];
                if (value == "classification") config.task_type = TaskType::Classification;
                else if (value == "regression") config.task_type = TaskType::Regression;
                else throw std::invalid_argument("--task must be classification or regression");
                continue;
            }

            if (argument == "--no-header") {
                config.csv.has_header = false;
                continue;
            }

            if (argument == "--no-stratify") {
                config.split.stratify = false;
                continue;
            }

            if (i + 1 >= argc) {
                throw std::invalid_argument(
                    "prepare_data: missing value for " + argument
                );
            }

            const std::string value = argv[++i];

            if (argument == "--input") {
                config.input_path = value;
            } else if (argument == "--task") {
                if (value == "classification") config.task_type = TaskType::Classification;
                else if (value == "regression") config.task_type = TaskType::Regression;
                else throw std::invalid_argument("--task must be classification or regression");
            } else if (argument == "--output") {
                config.output_directory = value;
            } else if (argument == "--target") {
                config.target_column = value;
            } else if (argument == "--delimiter") {
                if (value.size() != 1) {
                    throw std::invalid_argument(
                        "prepare_data: delimiter must be one character"
                    );
                }

                config.csv.delimiter = value[0];
            } else if (argument == "--missing") {
                config.csv.missing_value = value;
            } else if (argument == "--prefix") {
                config.csv.generated_column_prefix = value;
            } else if (argument == "--test-size") {
                config.split.test_size = std::stod(value);
            } else if (argument == "--seed") {
                config.split.random_state =
                    static_cast<std::uint32_t>(std::stoul(value));
            } else if (argument == "--max-unique") {
                config.inference.max_categorical_unique =
                    std::stoull(value);
            } else if (argument == "--max-ratio") {
                config.inference.max_categorical_ratio =
                    std::stod(value);
            } else {
                throw std::invalid_argument(
                    "prepare_data: unknown argument: " + argument
                );
            }
        }

        prepare_data(config);

        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr
            << "Error: " << error.what() << '\n';

        return EXIT_FAILURE;
    }
}
