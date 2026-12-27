import argparse
import json
import math
from pathlib import Path
from typing import Dict, List


def _load_records(path: Path) -> Dict[str, Dict]:
    recs: Dict[str, Dict] = {}
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    for fp in files:
        for line in fp.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                recs[r["cell_id"]] = r
    return recs


def mcnemar_two_sided_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    if n <= 1000:
        total = sum(math.comb(n, i) for i in range(k + 1))
        return min(1.0, 2.0 * total * (0.5 ** n))
    z = max(0.0, abs(b - c) - 1.0) / math.sqrt(n)
    return min(1.0, math.erfc(z / math.sqrt(2.0)))


def summarize_group(name: str, ids: List[str], direct: Dict[str, Dict], method: Dict[str, Dict]) -> Dict:
    n = len(ids)
    d_succ = sum(int(direct[i]["success"]) for i in ids)
    m_succ = sum(int(method[i]["success"]) for i in ids)
    rescued = sum(1 for i in ids if (not direct[i]["success"]) and method[i]["success"])
    harmed = sum(1 for i in ids if direct[i]["success"] and (not method[i]["success"]))
    intervened = [i for i in ids if method[i].get("intervened", False)]
    int_r = sum(1 for i in intervened if (not direct[i]["success"]) and method[i]["success"])
    int_h = sum(1 for i in intervened if direct[i]["success"] and (not method[i]["success"]))
    d_sr = 100.0 * d_succ / max(n, 1)
    m_sr = 100.0 * m_succ / max(n, 1)
    return {
        "group": name,
        "n": n,
        "direct_sr": round(d_sr, 2),
        "s2ctrl_sr": round(m_sr, 2),
        "delta_pp": round(m_sr - d_sr, 2),
        "all_rescued": rescued,
        "all_harmed": harmed,
        "int_rate": round(100.0 * len(intervened) / max(n, 1), 2),
        "int_rescued": int_r,
        "int_harmed": int_h,
        "p_value": mcnemar_two_sided_p(rescued, harmed),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--direct", type=Path, required=True)
    ap.add_argument("--s2ctrl", type=Path, required=True)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    direct = _load_records(args.direct)
    method = _load_records(args.s2ctrl)
    common = sorted(set(direct.keys()) & set(method.keys()))
    if not common:
        raise ValueError("No overlapping cell_id entries between direct and s2ctrl.")

    groups = [
        ("Standard", [i for i in common if direct[i]["mode"] == "standard"]),
        ("Position", [i for i in common if direct[i]["mode"] == "swap"]),
        ("Task", [i for i in common if direct[i]["mode"] == "task"]),
        ("Pos+Task", [i for i in common if direct[i]["mode"] in ("swap", "task")]),
        ("Object", [i for i in common if direct[i]["mode"] == "object"]),
        ("Language", [i for i in common if direct[i]["mode"] == "lan"]),
        ("4-Perturb", [i for i in common if direct[i]["mode"] != "standard"]),
        ("All-5", common),
    ]
    rows = [summarize_group(name, ids, direct, method) for name, ids in groups if ids]
    header = f"{'Group':<12} {'N':>6} {'Direct':>8} {'S2Ctrl':>8} {'Delta':>8} {'Int%':>7} {'Int R/H':>10} {'McNemar p':>12}"
    print(header)
    print("-" * len(header))
    for r in rows:
        rh = f"{r['int_rescued']}/{r['int_harmed']}"
        print(
            f"{r['group']:<12} {r['n']:>6d} {r['direct_sr']:>7.2f}% {r['s2ctrl_sr']:>7.2f}% "
            f"{r['delta_pp']:>+7.2f} {r['int_rate']:>6.2f}% {rh:>10} {r['p_value']:>12.3e}"
        )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
