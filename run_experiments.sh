#!/bin/bash

# output directory
TEST_DIR="test"
mkdir -p $TEST_DIR

# clean old files
rm -f output_*.txt
rm -f $TEST_DIR/output_*.txt
rm -f $TEST_DIR/experimental_results.txt

RESULTS_FILE="$TEST_DIR/experimental_results.txt"
echo "=== EXPERIMENTAL EVALUATION RESULTS (S=500, K=256) ===" > $RESULTS_FILE

for D in 1000 5000 10000 25000
do
    echo "==================================================" >> $RESULTS_FILE
    echo "RUNNING EXPERIMENTS FOR D = $D" >> $RESULTS_FILE
    echo "==================================================" >> $RESULTS_FILE

    # Exact Search
    echo "Running Exact Search (D=$D)..."
    echo -e "\n--- EXACT SEARCH (D=$D) ---" >> $RESULTS_FILE
    ./build/search-hp -hp hpatches -mir mirflickr -split split.txt -vocab 256 -S 500 -D $D -set test -o $TEST_DIR/output_exact.txt -seed 1 -cache -exact >> $RESULTS_FILE

    # LSH Search
    echo "Running LSH Search (D=$D)..."
    echo -e "\n--- LSH SEARCH (D=$D) ---" >> $RESULTS_FILE
    ./build/search-hp -hp hpatches -mir mirflickr -split split.txt -vocab 256 -S 500 -D $D -set test -o $TEST_DIR/output_lsh.txt -seed 1 -cache -lsh -k 4 -L 5 -w 1.0 >> $RESULTS_FILE

    # Hypercube Search
    echo "Running Hypercube Search (D=$D)..."
    echo -e "\n--- HYPERCUBE SEARCH (D=$D) ---" >> $RESULTS_FILE
    ./build/search-hp -hp hpatches -mir mirflickr -split split.txt -vocab 256 -S 500 -D $D -set test -o $TEST_DIR/output_cube.txt -seed 1 -cache -hypercube -kproj 14 -w 1.0 -M 1000 -probes 50 >> $RESULTS_FILE

    # IVFFlat Search
    echo "Running IVFFlat Search (D=$D)..."
    echo -e "\n--- IVFFLAT SEARCH (D=$D) ---" >> $RESULTS_FILE
    ./build/search-hp -hp hpatches -mir mirflickr -split split.txt -vocab 256 -S 500 -D $D -set test -o $TEST_DIR/output_ivfflat.txt -seed 1 -cache -ivfflat -kclusters 20 -nprobe 5 >> $RESULTS_FILE

    # IVFPQ Search
    echo "Running IVFPQ Search (D=$D)..."
    echo -e "\n--- IVFPQ SEARCH (D=$D) ---" >> $RESULTS_FILE
    ./build/search-hp -hp hpatches -mir mirflickr -split split.txt -vocab 256 -S 500 -D $D -set test -o $TEST_DIR/output_ivfpq.txt -seed 1 -cache -ivfpq -kclusters 20 -nprobe 5 -M 8 -nbits 8 >> $RESULTS_FILE
done

echo "All experiments with S=500 completed! Results saved to $RESULTS_FILE."
