#include <ml/data/dataset.hpp>
#include <ml/models/matrix.hpp>

#include <iostream>
#include <vector>
#include <string>

bool matrix_equal(const Matrix &a, const Matrix &b) {
    if (a.rows() != b.rows())
        return false;
    if (a.cols() != b.cols())
        return false;

    const auto &da = a.data();
    const auto &db = b.data();
    if (da.size() != db.size())
        return false;

    for (std::size_t i = 0; i < da.size(); i++) {
        if (da[i] != db[i])
            return false;
    }
    return true;
}

int main() {
    Dataset dataset("data/crx.csv");
    Matrix &original = dataset.preprocess();

    original.save_binary("data/binary.bin");

    Matrix copy;
    copy.load_binary("data/binary.bin");

    Matrix column_major;
    column_major.set_size(2, 3);
    column_major.set_layout(MatrixLayout::ColumnMajor);
    column_major.data() = {1, 4, 2, 5, 3, 6};
    column_major.save_binary("data/_column_major.bin");
    Matrix column_copy;
    column_copy.load_binary("data/_column_major.bin");
    std::remove("data/_column_major.bin");
    if (column_copy.layout() != MatrixLayout::ColumnMajor || column_copy(1, 2) != 6.0) {
        std::cout << "Binary: layout round-trip failed" << std::endl;
        return 1;
    }

    if (!matrix_equal(original, copy)) {
        std::cout << "Binary: Тест провален" << std::endl;
        return 1;
    } else {
        std::cout << "Binary: Тест успешен" << std::endl;
        return 0;
    }
}