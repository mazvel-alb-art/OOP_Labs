#include <ml/preprocessing/lab5_pipeline.hpp>
#include <ml/config/model_config.hpp>
#include <ml/models/RandomForestClassifier.hpp>
#include <ml/models/RandomForestRegressor.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>

namespace {
bool val(const std::optional<std::string> &s, double &x) {
    if (!s || *s == "?" || *s == "NA" || s->empty())
        return false;
    try {
        size_t n = 0;
        x = std::stod(*s, &n);
        return n == s->size() && std::isfinite(x);
    } catch (...) {
        return false;
    }
}
class ForestModel {
    bool cls_;
    std::unique_ptr<RandomForestClassifier> classifier_;
    std::unique_ptr<RandomForestRegressor> regressor_;

  public:
    ForestModel(bool cls, const Matrix &x, const std::vector<double> &y, const ModelSearchResult &r,
                uint32_t seed)
        : cls_(cls) {
        if (cls_) {
            classifier_ = std::make_unique<RandomForestClassifier>(
                r.estimators, r.depth, 2, 1,
                MaxFeatures{r.max_features == "sqrt" ? MaxFeaturesMode::Sqrt : MaxFeaturesMode::All, 0},
                r.bootstrap, std::nullopt, seed, r.n_jobs);
            classifier_->fit(x, y);
        } else {
            regressor_ = std::make_unique<RandomForestRegressor>(
                r.estimators, r.depth, 2, 1,
                MaxFeatures{r.max_features == "sqrt" ? MaxFeaturesMode::Sqrt : MaxFeaturesMode::All, 0},
                r.bootstrap, std::nullopt, seed, r.n_jobs);
            regressor_->fit(x, y);
        }
    }
    std::vector<double> predict(const Matrix &x) const {
        return cls_ ? classifier_->predict(x) : regressor_->predict(x);
    }
};

double measure(const std::vector<double> &y, const std::vector<double> &p, const std::string &s) {
    auto m = compute_metrics(y, p, s);
    if (s == "mse")
        return m.mse;
    if (s == "mae")
        return m.mae;
    if (s == "r2")
        return m.r2;
    if (s == "accuracy")
        return m.accuracy;
    if (s == "precision")
        return m.precision;
    if (s == "recall")
        return m.recall;
    if (s == "f1")
        return m.f1;
    throw std::invalid_argument("unsupported scoring: " + s);
}
std::vector<double> predict_forest(const Matrix &train, const std::vector<double> &y,
                                   const Matrix &x, bool cls, const ModelSearchResult &r,
                                   uint32_t seed) {
    ForestModel model(cls, train, y, r, seed);
    return model.predict(x);
}
} // namespace
FittedForest::FittedForest(bool cls, const Matrix &x, const std::vector<double> &y,
                           const ModelSearchResult &r, uint32_t seed)
    : classification_(cls) {
    if (cls) {
        classifier_ = std::make_unique<RandomForestClassifier>(
            r.estimators, r.depth, 2, 1,
            MaxFeatures{r.max_features == "sqrt" ? MaxFeaturesMode::Sqrt : MaxFeaturesMode::All, 0},
            r.bootstrap, std::nullopt, seed, r.n_jobs);
        classifier_->fit(x, y);
    } else {
        regressor_ = std::make_unique<RandomForestRegressor>(
            r.estimators, r.depth, 2, 1,
            MaxFeatures{r.max_features == "sqrt" ? MaxFeaturesMode::Sqrt : MaxFeaturesMode::All, 0},
            r.bootstrap, std::nullopt, seed, r.n_jobs);
        regressor_->fit(x, y);
    }
}
std::vector<double> FittedForest::predict(const Matrix &x) const {
    return classification_ ? classifier_->predict(x) : regressor_->predict(x);
}
void Preprocessor::fit(const RawDataset &d) {
    d.validate();
    if (config.numeric_imputation != "median" || config.numeric_scaling != "standard" ||
        config.categorical_imputation != "missing_category" ||
        config.categorical_encoding != "one_hot" || config.unknown_category != "missing_category") {
        throw std::invalid_argument("unsupported preprocessing strategy");
    }
    if (target >= d.column_count())
        throw std::invalid_argument("target index out of range");
    source_columns.clear();
    numeric.clear();
    medians.clear();
    means.clear();
    scales.clear();
    categories.clear();
    feature_names.clear();
    for (size_t j = 0; j < d.column_count(); ++j)
        if (j != target) {
            source_columns.push_back(j);
            bool isnum = d.columns[j].type == RawFeatureType::Numeric;
            std::vector<double> xs;
            std::set<std::string> cs;
            for (auto &r : d.rows) {
                double x;
                if (val(r[j], x))
                    xs.push_back(x);
                else if (r[j]) {
                    if (isnum)
                        throw std::invalid_argument("numeric column contains nonnumeric value: " +
                                                    d.columns[j].name + " value=" + *r[j]);
                    cs.insert(*r[j]);
                }
            }
            numeric.push_back(isnum);
            if (isnum) {
                if (xs.empty())
                    throw std::invalid_argument("numeric training column has no observed values: " +
                                                d.columns[j].name);
                std::sort(xs.begin(), xs.end());
                medians.push_back(config.numeric_imputation == "median" ? xs[xs.size() / 2] : 0.0);
                double mean = std::accumulate(xs.begin(), xs.end(), 0.) / xs.size(), v = 0;
                for (double z : xs)
                    v += (z - mean) * (z - mean);
                double sd = std::sqrt(v / xs.size());
                means.push_back(mean);
                scales.push_back(config.numeric_scaling == "standard" && sd > 0 ? sd : 1);
                categories.emplace_back();
                feature_names.push_back(d.columns[j].name);
            } else {
                medians.push_back(0);
                means.push_back(0);
                scales.push_back(1);
                std::vector<std::string> c(cs.begin(), cs.end());
                c.push_back(config.categorical_imputation == "missing_category" ? "__MISSING__" : "__UNKNOWN__");
                categories.push_back(c);
                for (auto &z : c)
                    feature_names.push_back(d.columns[j].name + "=" + z);
            }
        }
}
Matrix Preprocessor::transform(const RawDataset &d) const {
    d.validate();
    size_t cols = feature_names.size();
    Matrix x;
    x.set_size(d.row_count(), cols);
    x.data().assign(d.row_count() * cols, 0);
    size_t out = 0;
    for (size_t k = 0; k < source_columns.size(); ++k) {
        size_t j = source_columns[k];
        if (numeric[k]) {
            for (size_t i = 0; i < d.row_count(); ++i) {
                double z;
                if (!val(d.rows[i][j], z))
                    z = config.numeric_imputation == "median" ? medians[k] : 0.0;
                x(i, out) = config.numeric_scaling == "standard" ?
                    (z - means[k]) / scales[k] : z;
            }
            ++out;
        } else {
            for (size_t i = 0; i < d.row_count(); ++i) {
                std::string z = d.rows[i][j] ? *d.rows[i][j] : "__MISSING__";
                auto it = std::find(categories[k].begin(), categories[k].end(), z);
                if (it == categories[k].end()) {
                    const std::string fallback = z == "__MISSING__" ? "__MISSING__" :
                        (config.unknown_category == "missing_category" ? "__MISSING__" : "__UNKNOWN__");
                    it = std::find(categories[k].begin(), categories[k].end(), fallback);
                }
                x(i, out + size_t(it - categories[k].begin())) = 1;
            }
            out += categories[k].size();
        }
    }
    return x;
}
std::vector<double> Preprocessor::transform_target(const RawDataset &d,
                                                   const std::vector<std::string> &labels) const {
    std::vector<double> y;
    for (auto &r : d.rows) {
        if (!r[target])
            throw std::invalid_argument("missing target");
        double x;
        if (val(r[target], x))
            y.push_back(x);
        else {
            if (labels.empty()) {
                y.push_back(*r[target] == "+" ? 1.0 : (*r[target] == "-" ? 0.0 : 0.0));
                continue;
            }
            auto it = std::find(labels.begin(), labels.end(), *r[target]);
            if (it == labels.end())
                throw std::invalid_argument("unknown target label");
            y.push_back(double(it - labels.begin()));
        }
    }
    return y;
}
std::vector<std::vector<size_t>>
make_cv_folds(const RawDataset &d, size_t n, const std::string &target, uint32_t seed, bool strat) {
    if (n < 2 || d.row_count() < n)
        throw std::invalid_argument("invalid fold count");
    size_t ti = d.column_index(target);
    std::vector<std::vector<size_t>> folds(n);
    std::map<std::string, std::vector<size_t>> groups;
    for (size_t i = 0; i < d.row_count(); ++i) {
        if (!d.rows[i][ti])
            throw std::invalid_argument("missing target");
        groups[strat ? *d.rows[i][ti] : "all"].push_back(i);
    }
    std::mt19937 g(seed);
    size_t offset = 0;
    for (auto &[key, ids] : groups) {
        (void)key;
        if (strat && ids.size() < n)
            throw std::invalid_argument("a class has fewer samples than CV folds");
        std::shuffle(ids.begin(), ids.end(), g);
        for (size_t i = 0; i < ids.size(); ++i)
            folds[(offset + i) % n].push_back(ids[i]);
        offset = (offset + ids.size()) % n;
    }
    return folds;
}
MetricValues compute_metrics(const std::vector<double> &y, const std::vector<double> &p,
                             const std::string &task) {
    if (y.size() != p.size() || y.empty())
        throw std::invalid_argument("metric input mismatch");
    MetricValues m;
    double mu = std::accumulate(y.begin(), y.end(), 0.) / y.size(), ss = 0;
    for (size_t i = 0; i < y.size(); ++i) {
        double e = y[i] - p[i];
        m.mse += e * e;
        m.mae += std::abs(e);
        ss += (y[i] - mu) * (y[i] - mu);
    }
    m.mse /= y.size();
    m.mae /= y.size();
    m.r2 = ss ? 1 - m.mse * y.size() / ss : (m.mse == 0 ? 1 : 0);
    if (task == "mse" || task == "mae" || task == "r2")
        return m;
    std::set<double> classes(y.begin(), y.end());
    for (double c : classes) {
        double tp = 0, fp = 0, fn = 0;
        for (size_t i = 0; i < y.size(); ++i) {
            if (y[i] == c && p[i] == c)
                tp++;
            else if (y[i] != c && p[i] == c)
                fp++;
            else if (y[i] == c && p[i] != c)
                fn++;
        }
        double pr = tp + fp ? tp / (tp + fp) : 0, re = tp + fn ? tp / (tp + fn) : 0;
        m.precision += pr;
        m.recall += re;
        m.f1 += pr + re ? 2 * pr * re / (pr + re) : 0;
    }
    m.precision /= classes.size();
    m.recall /= classes.size();
    m.f1 /= classes.size();
    for (size_t i = 0; i < y.size(); ++i)
        m.accuracy += y[i] == p[i];
    m.accuracy /= y.size();
    return m;
}

ModelSearchResult tune_forest(const RawDataset &dataset, const std::string &target,
                              const SearchConfig &search,
                              const PreprocessingConfig &preprocessing) {
    return tune_forest_family(dataset, target, search, preprocessing);
}
std::vector<ImportanceValue>
permutation_importance(const RawDataset &test, const std::string &target, const Preprocessor &pp,
                       const FittedForest &model, const std::string &scoring,
                       size_t repeats, uint32_t seed) {
    if (repeats == 0) throw std::invalid_argument("importance repeats must be positive");
    const auto x = pp.transform(test);
    const auto y = pp.transform_target(test);
    const auto basePred = model.predict(x);
    const double base = measure(y, basePred, scoring);
    const size_t ti = test.column_index(target);
    std::mt19937 g(seed);
    std::vector<ImportanceValue> result;
    for (size_t j = 0; j < test.column_count(); ++j) if (j != ti) {
        std::vector<double> vals;
        for (size_t rep = 0; rep < repeats; ++rep) {
            RawDataset perm = test;
            std::vector<std::optional<std::string>> values;
            for (auto &row : perm.rows) values.push_back(row[j]);
            std::shuffle(values.begin(), values.end(), g);
            for (size_t i = 0; i < perm.row_count(); ++i) perm.rows[i][j] = values[i];
            const double score = measure(y, model.predict(pp.transform(perm)), scoring);
            vals.push_back(scoring == "mse" || scoring == "mae" ? score - base : base - score);
        }
        const double mean = std::accumulate(vals.begin(), vals.end(), 0.) / vals.size();
        double variance = 0;
        for (double v : vals) variance += (v - mean) * (v - mean);
        result.push_back({test.columns[j].name, mean, std::sqrt(variance / vals.size())});
    }
    std::sort(result.begin(), result.end(), [](const auto &a, const auto &b) { return a.mean > b.mean; });
    return result;
}
ModelSearchResult tune_forest_family(const RawDataset &d, const std::string &target,
                                     const SearchConfig &search,
                                     const PreprocessingConfig &preprocessing) {
    const bool cls = search.task == "classification";
    const auto parts = make_cv_folds(d, search.n_splits, target, search.cv_random_state, cls);
    ModelSearchResult best;
    best.score = search.scoring == "mse" || search.scoring == "mae" ? 1e100 : -1e100;
    best.max_features = search.max_features;
    best.bootstrap = search.bootstrap;
    best.random_state = search.model_random_state;
    best.n_jobs = search.n_jobs;
    const size_t ti = d.column_index(target);
    std::map<std::string, double> labels;
    if (cls) for (const auto &row : d.rows) if (row[ti] && !labels.count(*row[ti])) labels[*row[ti]] = double(labels.size());
    bool found = false;
    for (size_t depth : search.max_depth) for (size_t trees : search.estimators) {
        double sum = 0;
        for (size_t f = 0; f < search.n_splits; ++f) {
            RawDataset tr, va; tr.columns = va.columns = d.columns;
            for (size_t i = 0; i < d.row_count(); ++i) {
                const bool valid = std::find(parts[f].begin(), parts[f].end(), i) != parts[f].end();
                (valid ? va : tr).rows.push_back(d.rows[i]);
            }
            Preprocessor pp(preprocessing); pp.target = ti; pp.fit(tr);
            const Matrix tx = pp.transform(tr), vx = pp.transform(va);
            std::vector<double> ty, vy;
            for (const auto &row : tr.rows) ty.push_back(cls ? labels.at(*row[ti]) : std::stod(*row[ti]));
            for (const auto &row : va.rows) vy.push_back(cls ? labels.at(*row[ti]) : std::stod(*row[ti]));
            ModelSearchResult candidate{depth, trees, 0, search.max_features, search.bootstrap,
                                        search.model_random_state, search.n_jobs};
            const auto pred = predict_forest(tx, ty, vx, cls, candidate,
                                             search.model_random_state + static_cast<uint32_t>(f));
            sum += measure(vy, pred, search.scoring);
        }
        const double avg = sum / search.n_splits;
        if (!found || ((search.scoring == "mse" || search.scoring == "mae") ? avg < best.score : avg > best.score)) {
            best = {depth, trees, avg, search.max_features, search.bootstrap,
                    search.model_random_state, search.n_jobs};
            found = true;
        }
    }
    return best;
}
