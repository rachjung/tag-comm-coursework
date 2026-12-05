# Runs one seed of one arm on CPU and saves the console output to logs/.

set -e
SECONDS=0
CONFIG=$1
SEED=$2
STEPS=${3:-2000000}
mkdir -p logs
python scripts/run_experiment.py \
  --config-path exp_configs/mpe_simple_spread \
  --config-name "$CONFIG" \
  --seed "$SEED" \
  --cuda -1 \
  --training-steps "$STEPS" > "logs/${CONFIG}_s${SEED}.log" 2>&1
echo "Finished ${CONFIG} seed ${SEED} in ${SECONDS}s" | tee -a logs/timing.log