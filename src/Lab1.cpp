#include <iostream>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include "cxxopts.hpp"
#include "Dataset.hpp"

int main(int argc, char** argv){
    std::string input = "data/crx.csv", output = "data/binary.bin";
    std::size_t bins = 8;
    MissingValueStrategy impute = MissingValueStrategy::Median;
    ScalingStrategy scaling = ScalingStrategy::MinMax;
    CategoricalEncoding encoding = CategoricalEncoding::OneHot;
    bool options_were_provided = argc > 1;
    try {
        cxxopts::Options options(argv[0], "Lab 1: загрузка и предобработка датасета");
        options.add_options()
            ("i,input", "Путь к входному CSV", cxxopts::value<std::string>()->default_value(input))
            ("o,output", "Путь к бинарному результату", cxxopts::value<std::string>()->default_value(output))
            ("b,bins", "Число интервалов гистограммы (1..1000)", cxxopts::value<std::size_t>()->default_value("8"))
            ("impute", "Заполнение пропусков: mean, median, zero", cxxopts::value<std::string>()->default_value("median"))
            ("scale", "Масштабирование: minmax, standard, robust", cxxopts::value<std::string>()->default_value("minmax"))
            ("encoding", "Кодирование категорий: onehot, ordinal", cxxopts::value<std::string>()->default_value("onehot"))
            ("h,help", "Показать справку");
        const auto args = options.parse(argc, argv);
        if (args.count("help")) { std::cout << options.help() << std::endl; return 0; }
        input = args["input"].as<std::string>();
        output = args["output"].as<std::string>();
        bins = args["bins"].as<std::size_t>();
        if (input.empty() || output.empty()) throw std::invalid_argument("Пути --input и --output не должны быть пустыми");
        if (bins == 0 || bins > 1000) throw std::invalid_argument("--bins должен быть в диапазоне 1..1000");
        const std::string impute_value = args["impute"].as<std::string>();
        const std::string scale_value = args["scale"].as<std::string>();
        const std::string encoding_value = args["encoding"].as<std::string>();
        {
            const std::string& value = impute_value;
                if (value == "mean") impute = MissingValueStrategy::Mean;
                else if (value == "median") impute = MissingValueStrategy::Median;
                else if (value == "zero") impute = MissingValueStrategy::Zero;
                else throw std::invalid_argument("--impute: допустимы mean, median, zero");
        }
        {
            const std::string& value = scale_value;
                if (value == "minmax") scaling = ScalingStrategy::MinMax;
                else if (value == "standard") scaling = ScalingStrategy::Standard;
                else if (value == "robust") scaling = ScalingStrategy::Robust;
                else throw std::invalid_argument("--scale: допустимы minmax, standard, robust");
        }
        {
            const std::string& value = encoding_value;
                if (value == "onehot") encoding = CategoricalEncoding::OneHot;
                else if (value == "ordinal") encoding = CategoricalEncoding::Ordinal;
                else throw std::invalid_argument("--encoding: допустимы onehot, ordinal");
        }
    } catch (const std::exception& error) { std::cerr << "Ошибка параметров: " << error.what() << "\n"; return 2; }

    Dataset dataset(input, bins);
    if (!dataset.is_valid()) { std::cerr << "Не удалось загрузить корректный датасет: " << input << "\n"; return 1; }
    dataset.print_summary();

    bool save_result = options_were_provided;
    if (!options_were_provided) while (true){
        std::cout <<"Введите номер признака (-1 для выхода): "<<std::endl;
        int x;
        if (!(std::cin >> x)){
            std::cin.clear();
            std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
            std::cout << "Некорректный ввод, попробуйте ещё раз"<<std::endl;
            continue;
        }
        if (x == -1) break;
        if (x < 0){
            std::cout << "Номер должен быть >= 0"<<std::endl;
            continue;
        }
        dataset.statistics(x);
    }

    if (!options_were_provided) {
        std::cout << "Сохранить предобработанный датасет? (yes/no): " << std::endl;
        std::string answer;
        std::cin >> answer;
        save_result = answer == "yes" || answer == "Yes";
        if (!save_result && answer != "no" && answer != "No") std::cout << "Некорректный ответ" << std::endl;
    }
    if (!save_result) {
        std::cout << "Сохранение отменено" << std::endl;
        return 0;
    }

    try {
        Matrix& m = dataset.preprocess(impute, scaling, encoding);
        m.save_binary(output);
        std::cout << "Сохранено: " << output << " (" << m.rows() << " x " << m.cols() << ")\n";
        std::cout << "CSV: " << std::filesystem::file_size(input) << " байт\n";
        std::cout << "Binary: " << std::filesystem::file_size(output) << " байт\n";
    } catch (const std::exception& error) { std::cerr << "Ошибка обработки: " << error.what() << "\n"; return 1; }

    return 0;
}
