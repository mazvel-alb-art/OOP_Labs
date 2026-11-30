#include <ml/data/dataset.hpp>
#include <iostream>
#include <fstream>

int main() {
    const std::string edge_file = "data/_edge.csv";
    {
        std::ofstream out(edge_file);
        out << "num,constant,empty,category,target\n";
        out << "?,7,?,a,x\n";
        out << "2,7,?,b,y\n";
        out << "4,7,?,a,x\n";
    }
    Dataset edge(edge_file);
    if (!edge.is_valid() || edge.get_row_count() != 3) {
        std::remove(edge_file.c_str());
        std::cout << "Consistency: row count failed\n";
        return 1;
    }
    const auto info = edge.analyze();
    if (std::get<NumericFeatureInfo>(info.at("empty")).missing_count != 3) {
        std::remove(edge_file.c_str());
        std::cout << "Consistency: all-missing numeric summary failed\n";
        return 1;
    }
    NumericColumn constant;
    constant.values = {std::nullopt, 7.0, 7.0};
    std::vector<std::size_t> bins;
    edge.intervals(&constant, bins);
    if (bins.empty() || bins[0] != 2) {
        std::remove(edge_file.c_str());
        std::cout << "Consistency: constant histogram failed\n";
        return 1;
    }
    std::remove(edge_file.c_str());

    // Создаём временный CSV с разным числом полей в строках.
    const std::string bad_file = "data/_bad.csv";
    {
        std::ofstream out(bad_file);
        out << "A1,A2,A3\n";
        out << "1,2,3\n";
        out << "1,2\n"; // здесь только 2 поля вместо 3
        out << "1,2,3\n";
    }

    Dataset dataset(bad_file);

    if (dataset.is_valid()) {
        std::cout << "Consistency: тест провален — плохой CSV принят как валидный\n";
        std::remove(bad_file.c_str());
        return 1;
    }

    std::remove(bad_file.c_str());
    std::cout << "Consistency: тест пройден — плохой CSV отвергнут\n";
    return 0;
}