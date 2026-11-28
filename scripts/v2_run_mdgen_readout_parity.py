"""Check shared reference traces and short-segment scores against the corrected full comparator."""
import argparse
import json
from pathlib import Path

from scripts.smoke_bioemu2 import checksum
from scripts.v2_benchmark_task_coverage import _write
from scripts.v2_run_mdgen_full_cohort import DEFAULT as FULL
from scripts.v2_run_mdgen_training_length import DEFAULT as PILOT


def compare(stage):
    out = (PILOT if stage == "pilot" else FULL) / "length_readout"
    main = Path("results/benchmark/atlas_native_comparison_v2")
    artifacts = {str(folder / name): checksum(folder / name) for folder in (out, main)
                 for name in ("summary.json", "raw.json", "replay.json")}
    for folder in (out, main):
        summary = json.loads((folder/"summary.json").read_bytes())
        replay = json.loads((folder/"replay.json").read_bytes())
        if (summary["raw_sha256"] != artifacts[str(folder/"raw.json")]
                or replay["summary_sha256"] != artifacts[str(folder/"summary.json")]
                or summary["failures"] or replay["failures"]):
            raise ValueError("unverified native readout input")
    def rows(folder):
        records = json.loads((folder/"raw.json").read_bytes())["rows"]
        return {(r["system"],r["origin"],r["family"]):r for r in records}
    reference, checked = rows(main),rows(out)
    if len(checked) != (6 if stage=="pilot" else 84) or len(reference)!=84 or not set(checked) <= set(reference):
        raise ValueError("incompatible native comparison samples")
    for key, candidate in checked.items():
        source=reference[key]
        traces=candidate["readout_nm_or_rad"]
        if (any(candidate[k]!=source[k] for k in ("query","cluster","source_future_frames"))
                or traces["truth"][0] != source["truth"] or traces["mdgen_13"] != source["mdgen_path"]
                or candidate["scores"]["mdgen_13"]!=source["scores"]["mdgen"]
                or candidate["scores"]["persistence"]!=source["scores"]["persistence"]):
            raise ValueError(f"canonical deployment crosscheck differs for {key}")
    _write(out/"main_parity.json",dict(parents=artifacts,shared_task_windows=len(checked),exact_registered_scores=len(checked)*4,
           exact_native_leads=len(checked)*2*12,exact_reference_leads=len(checked)*12,code_sha256=checksum(Path(__file__)),
           failures=[]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("pilot","full"))
    compare(p.parse_args().stage)
