#include <ml/config/model_config.hpp>
#include <ml/config/preprocessing_config.hpp>
#include <ml/config/search_config.hpp>
#include <ml/preprocessing/lab5_pipeline.hpp>

#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
template <typename Function> void expect_error(Function function) {
    bool failed = false;
    try { function(); } catch (const std::exception &) { failed = true; }
    assert(failed);
}

void test_search_configs() {
    const SearchConfig shallow = load_search_config("configs/search_shallow_forest.json");
    const SearchConfig deep = load_search_config("configs/search_deep_forest.json");
    assert(shallow.max_depth == std::vector<std::size_t>({2, 3}));
    assert(shallow.estimators == std::vector<std::size_t>({10, 30}));
    assert(shallow.n_splits == 3 && shallow.cv_random_state == 17);
    assert(deep.max_depth == std::vector<std::size_t>({0}));
    assert(deep.estimators == std::vector<std::size_t>({10, 30}));

    RawDataset sample;
    sample.columns = {{"x", RawFeatureType::Numeric}, {"target", RawFeatureType::Categorical}};
    for (int i = 0; i < 12; ++i)
        sample.rows.push_back({{std::to_string(i)}, {i % 2 ? "+" : "-"}});
    SearchConfig one_candidate = shallow;
    one_candidate.n_splits = 2;
    one_candidate.estimators = {1};
    one_candidate.max_depth = {1};
    one_candidate.budget = 1;
    const auto selected = tune_forest_family(sample, "target", one_candidate,
                                               load_preprocessing_config("configs/preprocessing.json"));
    assert(selected.depth == 1 && selected.estimators == 1);

    const auto path = std::filesystem::temp_directory_path() / "lab5_invalid_search.json";
    { std::ofstream out(path); out << R"({"task":"classification"})"; }
    expect_error([&] { (void)load_search_config(path.string()); });
    { std::ofstream out(path); out << R"({"task":"classification","scoring":"f1","cv":{"n_splits":"3","random_state":17},"search":{"method":"grid","budget":1,"estimators":[1],"max_depth":[1]},"model":{"type":"random_forest","max_features":"sqrt","bootstrap":true,"random_state":42,"n_jobs":1}})"; }
    expect_error([&] { (void)load_search_config(path.string()); });
    std::filesystem::remove(path);
}

void test_preprocessing_config_and_unknown_categories() {
    const PreprocessingConfig config = load_preprocessing_config("configs/preprocessing.json");
    assert(config.numeric_imputation == "median");
    assert(config.numeric_scaling == "standard");
    assert(config.categorical_encoding == "one_hot");

    RawDataset train;
    train.columns = {{"x", RawFeatureType::Numeric}, {"category", RawFeatureType::Categorical},
                     {"target", RawFeatureType::Categorical}};
    train.rows = {{{"0"}, {"a"}, {"-"}}, {{"2"}, {"b"}, {"+"}}};
    Preprocessor pp(config);
    pp.target = 2;
    pp.fit(train);
    RawDataset unseen = train;
    unseen.rows[0][1] = "new-value";
    const Matrix transformed = pp.transform(unseen);
    assert(transformed.cols() == 4);
    assert(transformed(0, 3) == 1.0); // unknown category maps to the missing-category slot
}

void test_final_model_json_roundtrip() {
    const auto path = std::filesystem::temp_directory_path() / "lab5_model_config.json";
    ModelConfig config;
    config.task = "classification";
    config.scoring = "f1";
    config.model_type = "random_forest";
    config.max_depth = 0;
    config.n_estimators = 8;
    config.cv_score = 0.75;
    config.random_state = 19;
    save_model_config(path.string(), config);
    const ModelConfig loaded = load_model_config(path.string());
    assert(loaded.max_depth == 0 && loaded.n_estimators == 8);
    assert(loaded.random_state == 19 && loaded.cv_score == 0.75);
    std::filesystem::remove(path);
}
} // namespace

int main() {
    test_search_configs();
    test_preprocessing_config_and_unknown_categories();
    test_final_model_json_roundtrip();
    std::cout << "Config tests passed\n";
}
