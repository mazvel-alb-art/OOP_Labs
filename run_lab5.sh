
#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

SKIP_BUILD=false

for arg in "$@"; do
    case "$arg" in
        --skip-build)
            SKIP_BUILD=true
            ;;
        --help|-h)
            echo "Usage: ./run_lab5.sh [--skip-build] [--help]"
            echo ""
            echo "  --skip-build  Skip CMake configuration and compilation"
            echo "  --help        Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown argument: $arg" >&2
            exit 1
            ;;
    esac
done

step() {
    printf '\n========== %s ==========\n' "$1"
}

if [ "$SKIP_BUILD" = false ]; then
    step "1/6: Building project"

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build -j
else
    step "1/6: Skipping build"
fi

mkdir -p results

step "2/6: Preparing CRX dataset"

./build/prepare_data \
    --input data/crx.csv \
    --target A16 \
    --task classification \
    --output data/lab5 \
    --test-size 0.2 \
    --seed 42

step "3/6: Tuning shallow Random Forest"

./build/tune_model \
    --train data/lab5/train.csv \
    --schema data/lab5/schema.json \
    --target A16 \
    --config configs/search_shallow_forest.json \
    --preprocessing-config configs/preprocessing.json \
    --output results/shallow_forest.json

step "4/6: Tuning deep Random Forest"

./build/tune_model \
    --train data/lab5/train.csv \
    --schema data/lab5/schema.json \
    --target A16 \
    --config configs/search_deep_forest.json \
    --preprocessing-config configs/preprocessing.json \
    --output results/deep_forest.json

step "5/6: Evaluating models"

for family in shallow deep; do
    echo "Evaluating $family forest..."

    ./build/evaluate_model \
        --train data/lab5/train.csv \
        --test data/lab5/test.csv \
        --schema data/lab5/schema.json \
        --model "results/${family}_forest.json" \
        --preprocessing-config configs/preprocessing.json \
        --metrics "results/${family}_metrics.json" \
        --feature-importance \
        --importance "results/${family}_importance.csv" \
        --predictions "results/${family}_predictions.csv"
done

step "6/6: Running tests"

ctest --test-dir build --output-on-failure

step "Final test metrics"

python3 -m json.tool results/shallow_metrics.json
python3 -m json.tool results/deep_metrics.json

step "LAB 5 COMPLETED SUCCESSFULLY"

echo "Results saved in: $PROJECT_DIR/results"
