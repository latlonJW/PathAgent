# PathAgent

A tool-using LLM agent that verifies graph paths for knowledge graph completion on FB15k-237.
RotatE retrieves the top-20 candidates. An LLM agent (Qwen2.5-7B-Instruct, served by vLLM) then calls
deterministic tools over the **training graph** to collect path evidence, reranks the candidates and
cites a path for each of its top 3. Counterfactual tests (entity anonymization, edge deletion) measure
whether its decisions really depend on the graph.

```
query (h, r, ?) ─► RotatE top-20 ─► PathAgent (ReAct, ≤ 6 tool calls) ─► reranked list + cited paths
                                     │  get_rules(r)      mined path rules + confidence
                                     │  find_paths(c…)    paths E0→c of length ≤ 2, scored by rule conf
                                     │  entity_info(e)    degree / relations / name
```

The write-up is in [`report/final_report.md`](report/final_report.md).

## Layout

```
configs/default.yaml     all hyperparameters; override with --set a.b=x
pathagent/
  kg/                    triples, inverse relations (~r), training graph, stratified subsets
  retrieval/             RotatE training (PyKEEN) + filtered top-K retrieval
  rules/miner.py         path-rule mining, conf(p⇒r) = supp(p⇒r) / supp(p)
  tools/                 entity handles E0/E1… (+ anonymization), tool schemas, graph tools
  llm/                   OpenAI-compatible backend, SQLite cache, mock LLM for tests
  agent/                 prompts, ReAct loop, ranking/citation parsing
  baselines/             rotate / path (noisy-OR) / llm_notools / llm_static
  eval/                  metrics + bootstrap, citation faithfulness, edge-deletion interventions
  runner.py              method registry + concurrent, resumable JSONL runner
scripts/01…10_*.py       one script per pipeline step
slurm/                   GPU jobs: RotatE, valid ablation, test experiments
tests/test_pipeline.py   end-to-end test on a synthetic KG with a mock LLM (no GPU)
```

Design points:
- Tools only ever see `train`; rule mining excludes the target edge.
- A head query `(?, r, t)` is the tail query `(t, ~r, ?)`, so one code path handles both directions.
- All methods share `run(query, candidates, banned=, anonymize=) -> {"ranking": [...]}`, and the counterfactual runs reuse it.
- Temperature 0, deterministic tools and an LLM response cache make runs reproducible. Output JSONL files are resumable.

## Pipeline

| Step | Script | Output |
|---|---|---|
| 1 | `01_prepare_data.py` | `data/fb15k237/` (splits + entity names/descriptions) |
| 2 | `02_train_rotate.py` (GPU) | `outputs/rotate/` |
| 3 | `03_retrieve_candidates.py` (GPU) | `outputs/candidates/{valid,test}.jsonl` |
| 4 | `04_mine_rules.py` | `outputs/rules.json` |
| 5 | `05_build_subsets.py` | `outputs/subsets/` (test 1000, valid 200) |
| 6 | `06_run_method.py --method M [--anonymize] [--tag X]` | `outputs/runs/<exp>/<split>/M.jsonl` |
| 7 | `07_counterfactual.py --mode cited\|all\|random` | `cf_<mode>.jsonl` |
| 8 | `08_report.py --split S` | `outputs/runs/<exp>/report_<split>.md` |
| – | `09_cpu_analysis.py` | gold-path evidence stats + full-graph rule ranker (`outputs/analysis/`) |
| – | `10_plots.py` | `outputs/runs/<exp>/figures/` |

```bash
conda create -n pathagent python=3.11 -y && conda activate pathagent
pip install -r requirements.txt            # + `pip install vllm` for the LLM server
python tests/test_pipeline.py               # offline check with the mock LLM

python scripts/01_prepare_data.py && python scripts/04_mine_rules.py
sbatch slurm/01_rotate.slurm                                              # steps 2, 3, 5
MODEL=Qwen/Qwen2.5-7B-Instruct EXP=qwen7b sbatch slurm/03_ablations_valid.slurm
MODEL=Qwen/Qwen2.5-7B-Instruct EXP=qwen7b SPLIT=test sbatch slurm/02_agent.slurm
python scripts/10_plots.py --exp qwen7b
```

To debug a few queries against a running vLLM server: `python scripts/06_run_method.py --method pathagent --split valid --limit 5`.
Set `YOUR_ALLOCATION` in `slurm/*.slurm` before submitting.

## Results (test subset, 1,000 queries; gold ∈ top-20 for 64.8%)

| Method | MRR | H@1 | H@10 |
|---|---|---|---|
| RotatE | 0.359 | 0.261 | 0.563 |
| Path reranker | 0.337 | 0.235 | 0.550 |
| LLM, no tools | 0.308 | 0.208 | 0.516 |
| LLM, static evidence | 0.302 | 0.182 | 0.538 |
| PathAgent | 0.339 | 0.234 | 0.559 |

- Deleting the cited edges flips the top-1 answer 53.4% of the time, compared with 19.8% for the same number of random edges.
- Anonymizing entity names costs PathAgent 0.058 MRR and the tool-free LLM 0.065.
- 89% of the agent's citations are valid and grounded in tool outputs.

Full tables: `outputs/runs/qwen7b/report_test.md`.
