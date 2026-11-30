#include <ml/data/dataset_metadata.hpp>
#include <ml/config/model_config.hpp>
#include <ml/config/preprocessing_config.hpp>
#include <ml/models/RandomForestClassifier.hpp>
#include <ml/models/RandomForestRegressor.hpp>
#include <ml/preprocessing/lab5_pipeline.hpp>

#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>

namespace {

struct Arguments {
    std::string train_path;
    std::string test_path;
    std::string schema_path;
    std::string model_path;
    std::string metrics_path;
    std::string importance_path;
    std::string predictions_path;
    std::string preprocessing_config_path;
    std::size_t importance_repeats = 5;
    std::uint32_t importance_seed = 123;
};

void print_usage() {
    std::cerr << "Usage: evaluate_model"
              << " --train TRAIN.csv"
              << " --test TEST.csv"
              << " --schema schema.json"
              << " --model model.json"
              << " --preprocessing-config FILE"
              << " --metrics metrics.json"
              << " [--feature-importance]"
              << " [--importance FILE]"
              << " [--importance-repeats N]"
              << " [--importance-seed N]"
              << " [--predictions FILE]\n";
}

Arguments parse_arguments(int argc, char *argv[]) {
    Arguments args;
    bool feature_importance = false;

    for (int i = 1; i < argc; ++i) {
        const std::string option = argv[i];

        if (option == "--feature-importance") {
            feature_importance = true;
            continue;
        }

        if (i + 1 >= argc) {
            throw std::invalid_argument("missing value for " + option);
        }

        const std::string value = argv[++i];

        if (option == "--train") {
            args.train_path = value;
        } else if (option == "--test") {
            args.test_path = value;
        } else if (option == "--schema") {
            args.schema_path = value;
        } else if (option == "--model") {
            args.model_path = value;
        } else if (option == "--preprocessing-config") {
            args.preprocessing_config_path = value;
        } else if (option == "--metrics") {
            args.metrics_path = value;
        } else if (option == "--importance") {
            args.importance_path = value;
        } else if (option == "--importance-repeats") {
            args.importance_repeats = std::stoull(value);
        } else if (option == "--importance-seed") {
            args.importance_seed = static_cast<std::uint32_t>(std::stoul(value));
        } else if (option == "--predictions") {
            args.predictions_path = value;
        } else {
            throw std::invalid_argument("unknown option " + option);
        }
    }

    if (args.train_path.empty() || args.test_path.empty() || args.schema_path.empty() ||
        args.model_path.empty() || args.preprocessing_config_path.empty() || args.metrics_path.empty()) {
        throw std::invalid_argument("one or more required options are missing");
    }

    if (feature_importance && args.importance_path.empty()) {
        throw std::invalid_argument("--feature-importance requires --importance FILE");
    }

    return args;
}

void write_metrics(const std::string &path, const MetricValues &test, const MetricValues &train) {
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("cannot write metrics file: " + path);
    }

    output << "{\n"
           << "  \"test_accuracy\": " << test.accuracy << ",\n"
           << "  \"test_precision\": " << test.precision << ",\n"
           << "  \"test_recall\": " << test.recall << ",\n"
           << "  \"test_f1\": " << test.f1 << ",\n"
           << "  \"test_mse\": " << test.mse << ",\n"
           << "  \"test_mae\": " << test.mae << ",\n"
           << "  \"test_r2\": " << test.r2 << ",\n"
           << "  \"train_accuracy\": " << train.accuracy << ",\n"
           << "  \"train_f1\": " << train.f1 << ",\n"
           << "  \"train_mse\": " << train.mse << "\n"
           << "}\n";

    if (!output) {
        throw std::runtime_error("error while writing metrics file: " + path);
    }
}

void write_predictions(const std::string &path, const std::vector<double> &actual,
                       const std::vector<double> &predicted) {
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("cannot write predictions file: " + path);
    }

    output << "actual,predicted\n";
    for (std::size_t i = 0; i < predicted.size(); ++i) {
        output << actual[i] << ',' << predicted[i] << '\n';
    }
}

void write_importance(const std::string &path, const std::vector<ImportanceValue> &importance) {
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("cannot write importance file: " + path);
    }

    output << "feature,mean_importance,std\n";
    for (const auto &value : importance) {
        output << '"' << value.feature << "\"," << value.mean << ',' << value.standard_deviation
               << '\n';
    }
}

} // namespace

int main(int argc, char *argv[]) {
    try {
        const Arguments args = parse_arguments(argc, argv);

        RawDataset train = load_raw_csv(args.train_path);
        RawDataset test = load_raw_csv(args.test_path);

        const DatasetMetadata train_metadata = load_dataset_schema(train, args.schema_path);
        const DatasetMetadata test_metadata = load_dataset_schema(test, args.schema_path);

        if (train_metadata.target_column != test_metadata.target_column ||
            train_metadata.task_type != test_metadata.task_type) {
            throw std::runtime_error("train/test metadata mismatch");
        }

        const ModelConfig loaded_config = load_model_config(args.model_path);
        const bool classification = loaded_config.task == "classification";
        const std::string scoring = loaded_config.scoring;

        if (classification != (train_metadata.task_type == TaskType::Classification)) {
            throw std::runtime_error("model config task mismatch");
        }

        const PreprocessingConfig preprocessing_config =
            load_preprocessing_config(args.preprocessing_config_path);
        Preprocessor preprocessor(preprocessing_config);
        preprocessor.target = train.column_index(train_metadata.target_column);

        if (classification) {
            std::set<std::string> labels;
            for (const auto &row : train.rows) {
                labels.insert(*row[preprocessor.target]);
            }
            preprocessor.target_labels.assign(labels.begin(), labels.end());
        }

        preprocessor.fit(train);

        const Matrix train_features = preprocessor.transform(train);
        const Matrix test_features = preprocessor.transform(test);
        const std::vector<double> train_targets =
            preprocessor.transform_target(train, preprocessor.target_labels);
        const std::vector<double> test_targets =
            preprocessor.transform_target(test, preprocessor.target_labels);

        const ModelSearchResult model_config{loaded_config.max_depth, loaded_config.n_estimators,
            loaded_config.cv_score, loaded_config.max_features, loaded_config.bootstrap,
            static_cast<std::uint32_t>(loaded_config.random_state), loaded_config.n_jobs};
        FittedForest model(classification, train_features, train_targets, model_config,
                           static_cast<std::uint32_t>(loaded_config.random_state));

        const std::vector<double> train_predictions = model.predict(train_features);
        const std::vector<double> test_predictions = model.predict(test_features);

        const MetricValues test_metrics = compute_metrics(test_targets, test_predictions, scoring);
        const MetricValues train_metrics =
            compute_metrics(train_targets, train_predictions, scoring);

        write_metrics(args.metrics_path, test_metrics, train_metrics);

        if (!args.predictions_path.empty()) {
            write_predictions(args.predictions_path, test_targets, test_predictions);
        }

        if (!args.importance_path.empty()) {
            const auto importance =
                permutation_importance(test, train_metadata.target_column, preprocessor,
                                       model, scoring, args.importance_repeats, args.importance_seed);
            write_importance(args.importance_path, importance);
        }

        return 0;
    } catch (const std::exception &error) {
        std::cerr << "Error: " << error.what() << '\n';
        print_usage();
        return 1;
    }
}
