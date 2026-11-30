# Лабораторная 5: Random Forest и permutation importance

Проект использует C++20, CMake 3.24 и `nlohmann/json` (установить на macOS: `brew install nlohmann-json`). Исходная таблица CRX — `data/crx.csv`, целевая колонка `A16` (`+`/`-`). Для регрессии используется синтетический smoke-набор, генерируемый тестом.

## Сборка

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Запуск CRX

```sh
./build/prepare_data --input data/crx.csv --target A16 --task classification --output data/lab5 --test-size 0.2 --seed 42
./build/tune_model --train data/lab5/train.csv --schema data/lab5/schema.json --target A16 --family shallow --output results/shallow_forest.json --folds 3 --seed 17
./build/tune_model --train data/lab5/train.csv --schema data/lab5/schema.json --target A16 --family deep --output results/deep_forest.json --folds 3 --seed 17
./build/evaluate_model --train data/lab5/train.csv --test data/lab5/test.csv --schema data/lab5/schema.json --model results/deep_forest.json --metrics results/deep_metrics.json --feature-importance --importance results/deep_importance.csv --predictions results/deep_predictions.csv
```

`max_depth=2` — мелкий лес; `max_depth=null` восстанавливается как `0` в реализации CART, то есть без ограничения. Для обоих поисков используется одна сетка `n_estimators={10,30}`, одинаковые стратифицированные folds и одна метрика F1. Препроцессор обучается заново внутри каждого CV fold и на полном train для финальной оценки. Средние и словари категорий берутся только из train; числовые признаки стандартизируются, пропуски заполняются train-медианой, неизвестные категории кодируются служебной категорией.

Permutation importance использует одну обученную модель и обученный препроцессор, меняет исходные столбцы test по одному, считает среднее ухудшение и стандартное отклонение по пяти повторениям. Значения могут быть отрицательными.

## Проверенный запуск

CRX, seed разбиения 42, 3 folds, seed CV 17: train 552 строк, test 138. CV: shallow F1 0.85365 (depth 3, 10 trees), deep F1 0.86330 (unlimited depth, 30 trees). На test accuracy/F1: shallow 0.86232/0.85839, deep 0.89855/0.89680. У глубокого леса train F1 0.99634 против test F1 0.89680 — заметный разрыв. Importance для обоих лесов сохранена в CSV со средним и стандартным отклонением. Повторная оценка deep дала побайтно те же metrics и importance.

Регрессионный smoke-run выполнен на временной синтетической таблице из 12 строк: shallow лес, 2 folds; CV MSE 3.28011, test MSE 0.629417 и R² 0.898844. Это проверка сквозной работы, не исследование качества.
