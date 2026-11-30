#ifndef ML_PREPROCESSING_CONFIG_HPP
#define ML_PREPROCESSING_CONFIG_HPP
#include <string>
struct PreprocessingConfig {
    std::string numeric_imputation = "median";
    std::string numeric_scaling = "standard";
    std::string categorical_imputation = "missing_category";
    std::string categorical_encoding = "one_hot";
    std::string unknown_category = "missing_category";
};
PreprocessingConfig load_preprocessing_config(const std::string &path);
#endif
