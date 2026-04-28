import argparse
import json
from typing import Dict, List, Set, Tuple


def as_layer_dict(d: Dict, key: str) -> Dict[int, List[int]]:
    return {int(k): v for k, v in d.get(key, {}).items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-path", default="neuron_scores_topk.json")
    parser.add_argument("--use-top-layers", action="store_true", help="count only layers in top_layers")
    parser.add_argument("--count-qk-twice", action="store_true", help="treat Q and K as separate components")
    args = parser.parse_args()

    with open(args.json_path, "r", encoding="utf-8") as f:
        d = json.load(f)

    q = as_layer_dict(d, "top_q_indices_per_layer")
    k = as_layer_dict(d, "top_k_indices_per_layer")
    v = as_layer_dict(d, "top_v_indices_per_layer")
    ffn = as_layer_dict(d, "top_ffn_indices_per_layer")

    all_layers = set(q) | set(k) | set(v) | set(ffn)
    if args.use_top_layers and "top_layers" in d and len(d["top_layers"]) > 0:
        layers = set(int(x) for x in d["top_layers"])
    else:
        layers = all_layers

    q_total = sum(len(q.get(l, [])) for l in layers)
    k_total = sum(len(k.get(l, [])) for l in layers)
    v_total = sum(len(v.get(l, [])) for l in layers)
    ffn_total = sum(len(ffn.get(l, [])) for l in layers)
    unique: Set[Tuple[int, str, int]] = set()

    for l in layers:
        for idx in q.get(l, []):
            comp = "q" if args.count_qk_twice else "qk"
            unique.add((l, comp, int(idx)))
        for idx in k.get(l, []):
            comp = "k" if args.count_qk_twice else "qk"
            unique.add((l, comp, int(idx)))
        for idx in v.get(l, []):
            unique.add((l, "v", int(idx)))
        for idx in ffn.get(l, []):
            unique.add((l, "ffn", int(idx)))

    print(f"Layers used: {sorted(layers)}")
    print(f"Q total:   {q_total}")
    print(f"K total:   {k_total}")
    print(f"V total:   {v_total}")
    print(f"FFN total: {ffn_total}")
    print(f"Raw sum (Q+K+V+FFN): {q_total + k_total + v_total + ffn_total}")
    print(f"Safety neuron count (unique tuples): {len(unique)}")


if __name__ == "__main__":
    main()