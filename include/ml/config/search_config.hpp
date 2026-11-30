#ifndef ML_SEARCH_CONFIG_HPP
#define ML_SEARCH_CONFIG_HPP
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
struct SearchConfig {
    std::string task;
    std::string scoring;
    std::size_t n_splits = 0;
    std::uint32_t cv_random_state = 0;
    std::string method;
    std::size_t budget = 0;
    std::vector<std::size_t> estimators;
    std::vector<std::size_t> max_depth;
    std::string model_type;
    std::string max_features;
    bool bootstrap = true;
    std::uint32_t model_random_state = 0;
    std::size_t n_jobs = 1;
};
SearchConfig load_search_config(const std::string &path);
#endif
