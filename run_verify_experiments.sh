#!/usr/bin/env bash
set -euo pipefail

BIN="./build/verify"
HP="hpatches"
MIR="mirflickr"
SPLIT="split.txt"
OUT_DIR="experiment_results"

# Base BoVW
VOCAB=256
S_MAX=500
SEED=1
P_CONF=0.99

# Stage-1 ANN hyperparameters
EXACT_ARGS="-exact"
LSH_ARGS="-lsh -k 4 -L 5 -w 4.0"
CUBE_ARGS="-hypercube -kproj 14 -w 4.0 -M 100 -probes 10"
IVFFLAT_ARGS="-ivfflat -kclusters 16 -nprobe 5"
IVFPQ_ARGS="-ivfpq -kclusters 16 -nprobe 5 -M 16 -nbits 4"

# Geometric verification parameters
BEST_RHO="0.72"
BEST_TAU="3.0"
BEST_TMAX="2000"
BEST_ADAPT="0"

mkdir -p "$OUT_DIR/phase1_random_search" "$OUT_DIR/phase2_c_sweep" "$OUT_DIR/phase3_test_benchmark"

run_case() {
    local out_file="$1"
    shift
    if [[ -f "$out_file" ]]; then
        echo "[SKIP] Already exists: $out_file"
        return 0
    fi
    echo "[RUN]  $out_file"
    "$BIN" -hp "$HP" -mir "$MIR" -split "$SPLIT" \
           -vocab "$VOCAB" -S "$S_MAX" -seed "$SEED" -cache \
           "$@" -o "$out_file"
}


# PHASE 1: Validation Random Search over (rho, tau, T_max, adaptive)
phase1_random_search() {
    echo "=== PHASE 1: Validation Random Search (C=50, D in {1000, 10000}) ==="
    # Format: "rho tau T_max adaptive"
    local configs=(
        "0.80 3.0 2000 1"
        "0.75 3.0 2000 1"
        "0.72 3.0 2000 1"
        "0.70 3.0 2000 1"
        "0.68 2.5 1500 1"
        "0.72 4.0 1500 1"
        "0.75 2.0 1000 1"
        "0.70 4.5 2500 1"
        "0.72 3.0 1000 1"
        "0.72 3.0 2000 0"
    )

    for D in 1000 10000; do
        for cfg_str in "${configs[@]}"; do
            read -r rho tau tmax adapt <<< "$cfg_str"
            local out="$OUT_DIR/phase1_random_search/val_D${D}_C50_rho${rho}_tau${tau}_T${tmax}_ad${adapt}.txt"
            run_case "$out" -set validation -D "$D" $EXACT_ARGS \
                     -C 50 -rho "$rho" -tau "$tau" -T "$tmax" -p "$P_CONF" -adaptive "$adapt"
        done
    done
}

# PHASE 2: Validation Candidate Count Sweep C in {20, 50, 100}
phase2_c_sweep() {
    echo "=== PHASE 2: Validation C Sweep (C in {20, 50, 100}, D in {1000, 10000}) ==="
    for D in 1000 10000; do
        for C in 20 50 100; do
            local out="$OUT_DIR/phase2_c_sweep/val_D${D}_C${C}_rho${BEST_RHO}_tau${BEST_TAU}_T${BEST_TMAX}_ad${BEST_ADAPT}.txt"
            run_case "$out" -set validation -D "$D" $EXACT_ARGS \
                     -C "$C" -rho "$BEST_RHO" -tau "$BEST_TAU" -T "$BEST_TMAX" -p "$P_CONF" -adaptive "$BEST_ADAPT"
        done
    done
}

# PHASE 3: Final Test Set Benchmark
# All 5 methods x D in {1000, 5000, 10000, 25000} x C in {20, 50, 100}
phase3_test_benchmark() {
    echo "=== PHASE 3: Final Test Benchmark (5 Methods x 4 D sizes x 3 C values) ==="
    local methods=("Exact" "LSH" "Hypercube" "IVFFlat" "IVFPQ")

    for D in 1000 5000 10000 25000; do
        for C in 20 50 100; do
            for m in "${methods[@]}"; do
                local m_args=""
                case "$m" in
                    Exact)     m_args="$EXACT_ARGS" ;;
                    LSH)       m_args="$LSH_ARGS" ;;
                    Hypercube) m_args="$CUBE_ARGS" ;;
                    IVFFlat)   m_args="$IVFFLAT_ARGS" ;;
                    IVFPQ)     m_args="$IVFPQ_ARGS" ;;
                esac
                local out="$OUT_DIR/phase3_test_benchmark/test_${m}_D${D}_C${C}_rho${BEST_RHO}_tau${BEST_TAU}_T${BEST_TMAX}.txt"
                run_case "$out" -set test -D "$D" $m_args \
                         -C "$C" -rho "$BEST_RHO" -tau "$BEST_TAU" -T "$BEST_TMAX" -p "$P_CONF" -adaptive "$BEST_ADAPT"
            done
        done
    done
}

# Usage:
#   ./run_verify_experiments.sh phase1
#   ./run_verify_experiments.sh phase2
#   ./run_verify_experiments.sh phase3
#   ./run_verify_experiments.sh all
MODE="${1:-all}"
case "$MODE" in
    phase1) phase1_random_search ;;
    phase2) phase2_c_sweep ;;
    phase3) phase3_test_benchmark ;;
    all)
        phase1_random_search
        phase2_c_sweep
        phase3_test_benchmark
        ;;
    *)
        echo "Usage: $0 {phase1|phase2|phase3|all}"
        exit 1
        ;;
esac

echo "Completed mode '$MODE'. Results stored in $OUT_DIR/."