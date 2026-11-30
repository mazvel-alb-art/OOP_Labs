#include <ml/config/search_config.hpp>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <fstream>
#include <set>
#include <limits>
#include <stdexcept>

SearchConfig load_search_config(const std::string &path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open search config: " + path);
    nlohmann::json j;
    try { file >> j; }
    catch (const nlohmann::json::exception &e) {
        throw std::runtime_error("invalid search JSON: " + std::string(e.what()));
    }
    try {
        SearchConfig c;
        c.task = j.at("task").get<std::string>();
        c.scoring = j.at("scoring").get<std::string>();
        const auto &cv = j.at("cv");
        c.n_splits = cv.at("n_splits").get<std::size_t>();
        c.cv_random_state = cv.at("random_state").get<std::uint32_t>();
        const auto &s = j.at("search");
        c.method = s.at("method").get<std::string>();
        c.budget = s.at("budget").get<std::size_t>();
        c.estimators = s.at("estimators").get<std::vector<std::size_t>>();
        for (const auto &d : s.at("max_depth"))
            c.max_depth.push_back(d.is_null() ? 0 : d.get<std::size_t>());
        const auto &m = j.at("model");
        c.model_type = m.at("type").get<std::string>();
        c.max_features = m.at("max_features").get<std::string>();
        c.bootstrap = m.at("bootstrap").get<bool>();
        c.model_random_state = m.at("random_state").get<std::uint32_t>();
        c.n_jobs = m.at("n_jobs").get<std::size_t>();
        if (c.task != "classification" && c.task != "regression")
            throw std::invalid_argument("task must be classification or regression");
        const std::set<std::string> cls_scores{"accuracy", "precision", "recall", "f1"};
        const std::set<std::string> reg_scores{"mse", "mae", "r2"};
        if ((c.task == "classification" && !cls_scores.count(c.scoring)) ||
            (c.task == "regression" && !reg_scores.count(c.scoring)))
            throw std::invalid_argument("scoring is not valid for task");
        if (c.n_splits < 2 || c.budget == 0 || c.method != "grid" ||
            c.model_type != "random_forest" || c.max_features != "sqrt" || c.n_jobs == 0 ||
            c.estimators.empty() || c.max_depth.empty())
            throw std::invalid_argument("invalid or unsupported search settings");
        if (c.estimators.size() > std::numeric_limits<std::size_t>::max() / c.max_depth.size())
            throw std::invalid_argument("search grid size overflows size_t");
        if (std::any_of(c.estimators.begin(), c.estimators.end(), [](auto n) { return n == 0; }))
            throw std::invalid_argument("estimators values must be positive");
        if (std::set<std::size_t>(c.estimators.begin(), c.estimators.end()).size() != c.estimators.size() ||
            std::set<std::size_t>(c.max_depth.begin(), c.max_depth.end()).size() != c.max_depth.size())
            throw std::invalid_argument("search grid values must be unique");
        if (c.budget != c.estimators.size() * c.max_depth.size())
            throw std::invalid_argument("grid budget must equal estimators x max_depth size");
        return c;
    } catch (const nlohmann::json::exception &e) {
        throw std::runtime_error("invalid search config fields/types: " + std::string(e.what()));
    }
}
