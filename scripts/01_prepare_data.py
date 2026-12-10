"""Step 1: dump FB15k-237 splits to TSV and download MID -> name/description maps.

  python scripts/01_prepare_data.py                 # via PyKEEN (default)
  python scripts/01_prepare_data.py --source kgbert # plain download, no PyKEEN needed
"""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pathagent.config import base_parser, parse_config  # noqa: E402
from pathagent.kg.dataset import KGDataset, write_triples  # noqa: E402

KGBERT = "https://raw.githubusercontent.com/yao8839836/kg-bert/master/data/FB15k-237/{}.tsv"


def main():
    p = base_parser(__doc__)
    p.add_argument("--source", choices=["pykeen", "kgbert"], default="pykeen")
    args, cfg = parse_config(p)
    out = Path(cfg["paths"]["data_dir"])
    out.mkdir(parents=True, exist_ok=True)

    if args.source == "pykeen":
        from pykeen.datasets import FB15k237
        ds = FB15k237()
        for name, tf in (("train", ds.training), ("valid", ds.validation), ("test", ds.testing)):
            write_triples(out / f"{name}.tsv", tf.triples.tolist())
    else:
        for name, remote in (("train", "train"), ("valid", "dev"), ("test", "test")):
            urllib.request.urlretrieve(KGBERT.format(remote), out / f"{name}.tsv")

    for key, fname in (("entity_text_url", "entity2text.txt"), ("entity_desc_url", "entity2textlong.txt")):
        if not (out / fname).exists():
            urllib.request.urlretrieve(cfg["data"][key], out / fname)

    ds = KGDataset.load(out)
    named = sum(e in ds.names for e in ds.entities)
    print(f"entities={len(ds.entities)} relations={len(ds.relations)} "
          f"train={len(ds.train)} valid={len(ds.valid)} test={len(ds.test)} named={named}")


if __name__ == "__main__":
    main()
