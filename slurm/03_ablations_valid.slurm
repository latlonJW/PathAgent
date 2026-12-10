#!/bin/bash
# VALID subset only: smoke test + one small ablation (tool budget T). Fix settings here, then run test.
#   MODEL=Qwen/Qwen2.5-7B-Instruct EXP=qwen7b sbatch slurm/03_ablations_valid.slurm
#SBATCH -J pa-ablate
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH -A YOUR_ALLOCATION
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pathagent
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}; EXP=${EXP:-qwen7b}
vllm serve "$MODEL" --port 8000 --max-model-len 32768 --enable-auto-tool-choice --tool-call-parser hermes \
  > "logs/vllm-$SLURM_JOB_ID.log" 2>&1 &
VLLM_PID=$!; trap 'kill $VLLM_PID' EXIT
until curl -sf localhost:8000/v1/models > /dev/null; do sleep 15; done
export OPENAI_API_KEY=EMPTY
SET="llm.model=$MODEL run.exp=$EXP"

# 1) smoke test: 20 queries, read the transcripts by hand afterwards.
#    Separate exp dir, because 08_report intersects query ids across all runs in a directory.
python scripts/06_run_method.py --method pathagent --split valid --limit 20 --set $SET run.exp=${EXP}_smoke

# 2) baselines + tool-budget ablation on the 200-query valid subset
for m in rotate path llm_notools; do python scripts/06_run_method.py --method $m --split valid --set $SET; done
for T in 3 6; do python scripts/06_run_method.py --method pathagent --split valid --tag T$T --set $SET agent.max_tool_calls=$T; done
python scripts/08_report.py --split valid --set $SET
