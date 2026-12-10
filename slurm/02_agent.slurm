#!/bin/bash
# Steps 6-8 on test with a local vLLM server: E1 main comparison, E2 anonymization + edge deletion, report.
#   MODEL=Qwen/Qwen2.5-7B-Instruct EXP=qwen7b SPLIT=test sbatch slurm/02_agent.slurm
#SBATCH -J pa-agent
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH -A YOUR_ALLOCATION
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate pathagent

MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
EXP=${EXP:-qwen7b}
SPLIT=${SPLIT:-test}
SET="llm.model=$MODEL run.exp=$EXP"

# --- start vLLM (OpenAI-compatible, native tool calling) ---
vllm serve "$MODEL" --port 8000 --max-model-len 32768 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  > "logs/vllm-$SLURM_JOB_ID.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID' EXIT
until curl -sf localhost:8000/v1/models > /dev/null; do sleep 15; done
export OPENAI_API_KEY=EMPTY

# --- E1 main comparison (5 methods, same query ids) ---
for m in rotate path llm_notools llm_static pathagent; do
  python scripts/06_run_method.py --method $m --split $SPLIT --set $SET
done
# --- E2a anonymization (no-tools reference vs. full agent) ---
for m in llm_notools pathagent; do
  python scripts/06_run_method.py --method $m --split $SPLIT --anonymize --set $SET
done
# --- E2b evidence removal: cited vs. random control ("all" is optional, add it if time allows) ---
for mode in cited random; do
  python scripts/07_counterfactual.py --split $SPLIT --mode $mode --set $SET
done
python scripts/08_report.py --split $SPLIT --set $SET
