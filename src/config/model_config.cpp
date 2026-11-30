#include <ml/config/model_config.hpp>
#include <nlohmann/json.hpp>
#include <fstream>
#include <set>
#include <stdexcept>

ModelConfig load_model_config(const std::string &path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open model config: " + path);
    nlohmann::json j;
    try { file >> j; }
    catch (const nlohmann::json::exception &e) {
        throw std::runtime_error("invalid model JSON: " + std::string(e.what()));
    }
    try {
        ModelConfig c;
        c.task = j.at("task").get<std::string>();
        c.scoring = j.at("scoring").get<std::string>();
        const auto &model = j.at("model");
        c.model_type = model.at("type").get<std::string>();
        const auto &depth = model.at("max_depth");
        c.max_depth = depth.is_null() ? 0 : depth.get<std::size_t>();
        c.n_estimators = model.at("n_estimators").get<std::size_t>();
        c.cv_score = j.at("cv_score").get<double>();
        if (j.contains("model")) {
            c.max_features = model.value("max_features", std::string("sqrt"));
            c.bootstrap = model.value("bootstrap", true);
            c.random_state = model.value("random_state", std::size_t(42));
            c.n_jobs = model.value("n_jobs", std::size_t(1));
        }
        if ((c.task != "classification" && c.task != "regression") ||
            c.model_type != "random_forest" || c.n_estimators == 0 || c.n_jobs == 0 ||
            c.max_features != "sqrt")
            throw std::invalid_argument("invalid model config values");
        const std::set<std::string> classification_scores{"accuracy", "precision", "recall", "f1"};
        const std::set<std::string> regression_scores{"mse", "mae", "r2"};
        if ((c.task == "classification" && !classification_scores.count(c.scoring)) ||
            (c.task == "regression" && !regression_scores.count(c.scoring)))
            throw std::invalid_argument("scoring is not valid for model task");
        return c;
    } catch (const nlohmann::json::exception &e) {
        throw std::runtime_error("invalid model config fields/types: " + std::string(e.what()));
    }
}

void save_model_config(const std::string &path, const ModelConfig &c) {
    nlohmann::json j = {
        {"task", c.task}, {"scoring", c.scoring},
        {"model", {{"type", c.model_type},
                   {"max_depth", c.max_depth == 0 ? nlohmann::json(nullptr) : nlohmann::json(c.max_depth)},
                   {"n_estimators", c.n_estimators},
                   {"max_features", c.max_features}, {"bootstrap", c.bootstrap},
                   {"random_state", c.random_state}, {"n_jobs", c.n_jobs}}},
        {"cv_score", c.cv_score}
    };
    std::ofstream file(path);
    if (!file) throw std::runtime_error("cannot write model config: " + path);
    file << j.dump(2) << '\n';
}
