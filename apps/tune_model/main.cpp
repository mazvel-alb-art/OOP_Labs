#include <ml/config/model_config.hpp>
#include <ml/config/preprocessing_config.hpp>
#include <ml/config/search_config.hpp>
#include <ml/data/dataset_metadata.hpp>
#include <ml/preprocessing/lab5_pipeline.hpp>

#include <iostream>
#include <stdexcept>
#include <string>

namespace {
struct Arguments {
    std::string train_path, schema_path, target, search_config_path;
    std::string preprocessing_config_path, output_path;
};

void print_usage() {
    std::cerr << "Usage: tune_model --train FILE --schema FILE --target NAME"
                 " --config FILE --preprocessing-config FILE --output FILE\n";
}

Arguments parse_arguments(int argc, char *argv[]) {
    Arguments args;
    for (int i = 1; i < argc; ++i) {
        const std::string option = argv[i];
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + option);
        const std::string value = argv[++i];
        if (option == "--train") args.train_path = value;
        else if (option == "--schema") args.schema_path = value;
        else if (option == "--target") args.target = value;
        else if (option == "--config") args.search_config_path = value;
        else if (option == "--preprocessing-config") args.preprocessing_config_path = value;
        else if (option == "--output") args.output_path = value;
        else throw std::invalid_argument("unknown option " + option);
    }
    if (args.train_path.empty() || args.schema_path.empty() || args.target.empty() ||
        args.search_config_path.empty() || args.preprocessing_config_path.empty() || args.output_path.empty())
        throw std::invalid_argument("one or more required options are missing");
    return args;
}
} // namespace

int main(int argc, char *argv[]) {
    try {
        const Arguments args = parse_arguments(argc, argv);
        const SearchConfig search = load_search_config(args.search_config_path);
        const PreprocessingConfig preprocessing = load_preprocessing_config(args.preprocessing_config_path);
        RawDataset dataset = load_raw_csv(args.train_path);
        const DatasetMetadata metadata = load_dataset_schema(dataset, args.schema_path);
        if (metadata.target_column != args.target) throw std::invalid_argument("target does not match dataset schema");
        const std::string task = metadata.task_type == TaskType::Classification ? "classification" : "regression";
        if (search.task != task) throw std::invalid_argument("search config task does not match dataset schema");
        const ModelSearchResult result = tune_forest_family(dataset, args.target, search, preprocessing);
        ModelConfig output;
        output.task = search.task;
        output.scoring = search.scoring;
        output.model_type = search.model_type;
        output.max_depth = result.depth;
        output.n_estimators = result.estimators;
        output.cv_score = result.score;
        output.max_features = result.max_features;
        output.bootstrap = result.bootstrap;
        output.random_state = result.random_state;
        output.n_jobs = result.n_jobs;
        save_model_config(args.output_path, output);
        std::cout << "task=" << search.task << " scoring=" << search.scoring
                  << " depth=" << (result.depth ? std::to_string(result.depth) : "unlimited")
                  << " estimators=" << result.estimators << " CV=" << result.score << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "Error: " << error.what() << '\n';
        print_usage();
        return 1;
    }
}
