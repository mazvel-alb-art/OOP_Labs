#include <ml/preprocessing/lab5_pipeline.hpp>

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

namespace {

RawDataset make_classification_data() {
    RawDataset dataset;
    dataset.columns = {{"x", RawFeatureType::Numeric},
                       {"category", RawFeatureType::Categorical},
                       {"target", RawFeatureType::Categorical}};
    dataset.rows = {{{"0"}, {"a"}, {"-"}}, {{"1"}, {"b"}, {"+"}}, {{"2"}, {"a"}, {"-"}},
                    {{"3"}, {"b"}, {"+"}}, {{"4"}, {"a"}, {"-"}}, {{"5"}, {"b"}, {"+"}},
                    {{"6"}, {"a"}, {"-"}}, {{"7"}, {"b"}, {"+"}}, {{"8"}, {"a"}, {"-"}},
                    {{"9"}, {"b"}, {"+"}}};
    return dataset;
}

void test_preprocessing_and_folds() {
    RawDataset dataset = make_classification_data();

    Preprocessor preprocessor;
    preprocessor.target = 2;
    preprocessor.fit(dataset);

    const Matrix features = preprocessor.transform(dataset);
    assert(features.rows() == 10);
    assert(features.cols() == 4); // numeric feature plus three one-hot category slots

    const auto folds = make_cv_folds(dataset, 2, "target", 42, true);
    assert(folds.size() == 2);
}

void test_metrics() {
    const auto classification = compute_metrics({0, 1}, {0, 1}, "f1");
    assert(classification.f1 == 1.0);

    const auto constant_target = compute_metrics({1, 1}, {1, 1}, "r2");
    assert(constant_target.r2 == 1.0);
}

void test_model_and_permutation_importance() {
    RawDataset dataset = make_classification_data();

    Preprocessor preprocessor;
    preprocessor.target = 2;
    preprocessor.fit(dataset);

    const Matrix features = preprocessor.transform(dataset);
    const std::vector<double> targets = preprocessor.transform_target(dataset);
    const ModelSearchResult config{2, 2, 0.0};

    FittedForest model(true, features, targets, config, 4);
    const auto importance = permutation_importance(dataset, "target", preprocessor, model,
                                                   "f1", 2, 12);
    assert(importance.size() == 2);
    const std::vector<double> predictions = model.predict(features);
    assert(predictions.size() == targets.size());

    for (double prediction : predictions) {
        assert(std::isfinite(prediction));
    }
}

} // namespace

int main() {
    test_preprocessing_and_folds();
    test_metrics();
    test_model_and_permutation_importance();

    std::cout << "Lab5 tests passed\n";
}
