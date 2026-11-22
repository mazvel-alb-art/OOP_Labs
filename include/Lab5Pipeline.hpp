#ifndef LAB5_PIPELINE_HPP
#define LAB5_PIPELINE_HPP
#include "RawDataset.hpp"
#include "Matrix.hpp"
#include "RandomForestClassifier.hpp"
#include "RandomForestRegressor.hpp"
#include <memory>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
struct Preprocessor {
 std::size_t target=0; std::vector<std::size_t> source_columns;
 std::vector<bool> numeric; std::vector<double> medians,means,scales;
 std::vector<std::vector<std::string>> categories; std::vector<std::string> feature_names;
 void fit(const RawDataset&); Matrix transform(const RawDataset&) const;
 std::vector<double> transform_target(const RawDataset&, const std::vector<std::string>& labels = {}) const;
 std::vector<std::string> target_labels;
};
struct ModelSearchResult { std::size_t depth=0,estimators=20; double score=0; };
class FittedForest {
public:
 explicit FittedForest(bool classification,const Matrix&,const std::vector<double>&,const ModelSearchResult&,std::uint32_t seed=42);
 std::vector<double> predict(const Matrix&) const;
private:
 bool classification_;
 std::unique_ptr<RandomForestClassifier> classifier_;
 std::unique_ptr<RandomForestRegressor> regressor_;
};
std::vector<std::vector<std::size_t>> make_cv_folds(const RawDataset&,std::size_t,const std::string&,std::uint32_t,bool);
ModelSearchResult tune_forest(const RawDataset&,const std::string&,bool,std::size_t,std::uint32_t);
struct MetricValues { double accuracy=0,precision=0,recall=0,f1=0,mse=0,mae=0,r2=0; };
MetricValues compute_metrics(const std::vector<double>&,const std::vector<double>&,const std::string&);
struct ImportanceValue { std::string feature; double mean=0, standard_deviation=0; };
std::vector<ImportanceValue> permutation_importance(const RawDataset&,const std::string&,const Preprocessor&,const Matrix&,const std::vector<double>&,const ModelSearchResult&,bool,const std::string&,std::size_t,std::uint32_t);
void save_model_config(const std::string&,const ModelSearchResult&,bool,const std::string&);
ModelSearchResult load_model_config(const std::string&,bool&,std::string&);
ModelSearchResult tune_forest_family(const RawDataset&,const std::string&,bool,bool,std::size_t,std::uint32_t);
#endif
