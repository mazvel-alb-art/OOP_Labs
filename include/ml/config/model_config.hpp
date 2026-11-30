#ifndef ML_MODEL_CONFIG_HPP
#define ML_MODEL_CONFIG_HPP
#include <cstddef>
#include <string>
struct ModelConfig {
    std::string task;
    std::string scoring;
    std::string model_type;
    std::size_t max_depth = 0;
    std::size_t n_estimators = 0;
    double cv_score = 0.0;
    std::string max_features = "sqrt";
    bool bootstrap = true;
    std::size_t random_state = 42;
    std::size_t n_jobs = 1;
};
ModelConfig load_model_config(const std::string &path);
void save_model_config(const std::string &path, const ModelConfig &config);
#endif
