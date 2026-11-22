#include "RawDataset.hpp"

#include <fstream>
#include <sstream>
#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <cmath>
#include <set>
#include <nlohmann/json.hpp>

std::size_t RawDataset::column_index(const std::string& name) const {
    for (std::size_t i = 0; i < columns.size(); ++i) {
        if (columns[i].name == name) {
            return i;
        }
    }

    throw std::invalid_argument("RawDataset: column not found: " + name);
}
//
void RawDataset::validate() const {
    if (columns.empty()) {
        throw std::invalid_argument("RawDataset: no columns");
    }

    for (std::size_t i = 0; i < columns.size(); ++i) {
        if (columns[i].name.empty()) {
            throw std::invalid_argument("RawDataset: empty column name");
        }

        for (std::size_t j = i + 1; j < columns.size(); ++j) {
            if (columns[i].name == columns[j].name) {
                throw std::invalid_argument(
                    "RawDataset: duplicate column name: " + columns[i].name
                );
            }
        }
    }

    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].size() != columns.size()) {
            throw std::invalid_argument(
                "RawDataset: invalid number of cells in row " + std::to_string(i)
            );
        }
    }
}
//
RawDataset load_raw_csv(
    const std::string& path,
    const RawCsvConfig& config
) {
    std::ifstream file(path, std::ios::binary);

    if (!file.is_open()) {
        throw std::runtime_error(
            "RawDataset: cannot open file: " + path
        );
    }

    if (config.delimiter == '"' ||
        config.delimiter == '\r' ||
        config.delimiter == '\n') {
        throw std::invalid_argument(
            "RawDataset: invalid CSV delimiter"
        );
    }

    struct CsvField {
        std::string value;
        bool quoted = false;
    };

    auto read_record = [&](
        std::vector<CsvField>& fields
    ) -> bool {
        fields.clear();

        CsvField field;

        bool in_quotes = false;
        bool after_quotes = false;
        bool at_field_start = true;
        bool record_started = false;

        while (true) {
            const int next = file.get();

            if (next == std::char_traits<char>::eof()) {
                if (file.bad()) {
                    throw std::runtime_error(
                        "RawDataset: error while reading CSV"
                    );
                }

                if (in_quotes) {
                    throw std::runtime_error(
                        "RawDataset: unterminated quoted field"
                    );
                }

                if (!record_started) {
                    return false;
                }

                fields.push_back(std::move(field));
                return true;
            }

            const char ch = static_cast<char>(next);
            record_started = true;

            if (in_quotes) {
                if (ch == '"') {
                    if (file.peek() == '"') {
                        file.get();
                        field.value.push_back('"');
                    } else {
                        in_quotes = false;
                        after_quotes = true;
                    }
                } else {
                    field.value.push_back(ch);
                }

                continue;
            }

            if (after_quotes) {
                if (ch == config.delimiter) {
                    fields.push_back(std::move(field));
                    field = CsvField{};

                    after_quotes = false;
                    at_field_start = true;
                    continue;
                }

                if (ch == '\n' || ch == '\r') {
                    if (ch == '\r' && file.peek() == '\n') {
                        file.get();
                    }

                    fields.push_back(std::move(field));
                    return true;
                }

                throw std::runtime_error(
                    "RawDataset: unexpected character after closing quote"
                );
            }

            if (ch == config.delimiter) {
                fields.push_back(std::move(field));
                field = CsvField{};

                at_field_start = true;
                continue;
            }

            if (ch == '\n' || ch == '\r') {
                if (ch == '\r' && file.peek() == '\n') {
                    file.get();
                }

                fields.push_back(std::move(field));
                return true;
            }

            if (ch == '"') {
                if (!at_field_start) {
                    throw std::runtime_error(
                        "RawDataset: unexpected quote in unquoted field"
                    );
                }

                field.quoted = true;
                in_quotes = true;
                at_field_start = false;
                continue;
            }

            field.value.push_back(ch);
            at_field_start = false;
        }
    };

    RawDataset dataset;

    std::vector<CsvField> fields;

    if (!read_record(fields)) {
        throw std::runtime_error(
            "RawDataset: CSV file is empty: " + path
        );
    }

    const std::size_t column_count = fields.size();

    if (config.has_header) {
        for (const auto& field : fields) {
            dataset.columns.push_back({
                field.value,
                RawFeatureType::Categorical
            });
        }
    } else {
        for (std::size_t j = 0; j < column_count; ++j) {
            dataset.columns.push_back({
                config.generated_column_prefix +
                    std::to_string(j + 1),
                RawFeatureType::Categorical
            });
        }
    }

    auto append_row = [&](
        const std::vector<CsvField>& record
    ) {
        if (record.size() != column_count) {
            throw std::runtime_error(
                "RawDataset: inconsistent number of CSV columns"
            );
        }

        std::vector<std::optional<std::string>> row;
        row.reserve(column_count);

        for (const auto& field : record) {
            if (!field.quoted &&
                (field.value.empty() ||
                 field.value == config.missing_value ||
                 field.value == "\\N")) {
                row.push_back(std::nullopt);
            } else {
                row.push_back(field.value);
            }
        }

        dataset.rows.push_back(std::move(row));
    };

    if (!config.has_header) {
        append_row(fields);
    }

    while (read_record(fields)) {
        append_row(fields);
    }

    dataset.validate();

    return dataset;
}
//
void save_raw_csv(
    const RawDataset& dataset,
    const std::string& path
) {
    dataset.validate();

    std::ofstream file(path);

    if (!file.is_open()) {
        throw std::runtime_error(
            "RawDataset: cannot create file: " + path
        );
    }

    auto write_field = [&](const std::string& value) {
        file << '"';

        for (char ch : value) {
            if (ch == '"') {
                file << "\"\"";
            } else {
                file << ch;
            }
        }

        file << '"';
    };

    for (std::size_t j = 0; j < dataset.columns.size(); ++j) {
        if (j > 0) {
            file << ',';
        }

        write_field(dataset.columns[j].name);
    }

    file << '\n';

    for (const auto& row : dataset.rows) {
        for (std::size_t j = 0; j < row.size(); ++j) {
            if (j > 0) {
                file << ',';
            }

            if (!row[j].has_value()) {
                file << "\\N";
            } else {
                write_field(row[j].value());
            }
        }

        file << '\n';
    }

    if (!file) {
        throw std::runtime_error(
            "RawDataset: error while writing file: " + path
        );
    }
}
//
void infer_column_types(
    RawDataset& dataset,
    const std::string& excluded_column,
    const TypeInferenceConfig& config
) {
    dataset.validate();

    if (!std::isfinite(config.max_categorical_ratio) ||
        config.max_categorical_ratio < 0.0 ||
        config.max_categorical_ratio > 1.0) {
        throw std::invalid_argument(
            "RawDataset: max_categorical_ratio must be between 0 and 1"
        );
    }

    const std::size_t excluded_index =
        dataset.column_index(excluded_column);

    for (std::size_t j = 0; j < dataset.column_count(); ++j) {
        if (j == excluded_index) {
            continue;
        }

        bool all_numeric = true;
        std::size_t non_missing_count = 0;

        std::set<std::string> unique_values;

        for (const auto& row : dataset.rows) {
            const auto& cell = row[j];

            if (!cell.has_value()) {
                continue;
            }

            ++non_missing_count;

            const std::string& value = cell.value();
            unique_values.insert(value);

            try {
                std::size_t parsed_length = 0;

                const double number =
                    std::stod(value, &parsed_length);

                if (parsed_length != value.size() ||
                    !std::isfinite(number)) {
                    all_numeric = false;
                }
            } catch (const std::invalid_argument&) {
                all_numeric = false;
            } catch (const std::out_of_range&) {
                all_numeric = false;
            }
        }

        if (non_missing_count == 0 || !all_numeric) {
            dataset.columns[j].type = RawFeatureType::Categorical;
            continue;
        }

        const std::size_t unique_count = unique_values.size();

        const double unique_ratio =
            static_cast<double>(unique_count) /
            static_cast<double>(non_missing_count);

        if (unique_count <= config.max_categorical_unique &&
            unique_ratio <= config.max_categorical_ratio) {
            dataset.columns[j].type = RawFeatureType::Categorical;
        } else {
            dataset.columns[j].type = RawFeatureType::Numeric;
        }
    }
}
