"""Step 2: train RotatE on the training split (GPU). Expect filtered test MRR ~0.33."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pathagent.config import base_parser, parse_config, work_dir  # noqa: E402
from pathagent.kg.dataset import KGDataset  # noqa: E402
from pathagent.retrieval.rotate import train_rotate  # noqa: E402


def main():
    _, cfg = parse_config(base_parser(__doc__))
    ds = KGDataset.load(cfg["paths"]["data_dir"])
    metrics = train_rotate(ds, cfg["rotate"], work_dir(cfg, "rotate"))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
