#include <ml/config/preprocessing_config.hpp>
#include <nlohmann/json.hpp>
#include <fstream>
#include <stdexcept>

PreprocessingConfig load_preprocessing_config(const std::string &path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open preprocessing config: " + path);
    nlohmann::json json;
    try { file >> json; }
    catch (const nlohmann::json::exception &e) {
        throw std::runtime_error("invalid preprocessing JSON: " + std::string(e.what()));
    }
    try {
        PreprocessingConfig c;
        c.numeric_imputation = json.at("numeric").at("imputation").get<std::string>();
        c.numeric_scaling = json.at("numeric").at("scaling").get<std::string>();
        c.categorical_imputation = json.at("categorical").at("imputation").get<std::string>();
        c.categorical_encoding = json.at("categorical").at("encoding").get<std::string>();
        c.unknown_category = json.at("unknown_category").get<std::string>();
        if (c.numeric_imputation != "median" || c.numeric_scaling != "standard" ||
            c.categorical_imputation != "missing_category" ||
            c.categorical_encoding != "one_hot" || c.unknown_category != "missing_category")
            throw std::invalid_argument("unsupported preprocessing strategy");
        return c;
    } catch (const nlohmann::json::exception &e) {
        throw std::runtime_error("invalid preprocessing config fields: " + std::string(e.what()));
    }
}
