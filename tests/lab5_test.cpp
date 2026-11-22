#include "Lab5Pipeline.hpp"
#include <cassert>
#include <iostream>
#include <cmath>
int main(){RawDataset d;d.columns={{"x",RawFeatureType::Numeric},{"cat",RawFeatureType::Categorical},{"target",RawFeatureType::Categorical}};d.rows={{{"0"},{"a"},{"-"}},{{"1"},{"b"},{"+"}},{{"2"},{"a"},{"-"}},{{"3"},{"b"},{"+"}},{{"4"},{"a"},{"-"}},{{"5"},{"b"},{"+"}},{{"6"},{"a"},{"-"}},{{"7"},{"b"},{"+"}},{{"8"},{"a"},{"-"}},{{"9"},{"b"},{"+"}}};Preprocessor p;p.target=2;p.fit(d);auto x=p.transform(d);assert(x.rows()==10&&x.cols()==3);auto folds=make_cv_folds(d,2,"target",42,true);assert(folds.size()==2);auto m=compute_metrics({0,1},{0,1},"f1");assert(m.f1==1);auto constant=compute_metrics({1,1},{1,1},"r2");assert(constant.r2==1);ModelSearchResult r{2,2,0};auto y=p.transform_target(d);auto imp=permutation_importance(d,"target",p,x,y,r,true,"f1",2,12);assert(imp.size()==2);FittedForest model(true,x,y,r,4);auto pred=model.predict(x);assert(pred.size()==y.size());std::cout<<"Lab5 tests passed\n";}
