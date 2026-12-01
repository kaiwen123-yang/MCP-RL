"""CPU headroom for newly registered W62 paired collectors below their preferred width."""
import json
import time


E_PAIR_MARGIN = "w62-measured-E-pair-margin-v1"


def sampling_pair_margin(pool, current_margin, occupied_collectors):
    """Use the existing six-window measurement; keep a full core for transient work."""
    if current_margin != 2.0:
        return current_margin

    target_file = pool / "w62-sampling-target.json"
    sample_file = pool / "w62-measured-cpu-margin.json"
    if not target_file.is_file() or not sample_file.is_file():
        return current_margin

    target = json.loads(target_file.read_bytes())["preferred_active_E_collectors"]
    if occupied_collectors >= target:
        return current_margin

    sample = json.loads(sample_file.read_bytes())
    if sample["margin"] != 2.0 or time.time() - sample["wall"] > 28:
        return current_margin

    outside_peak = sample["maximum_recent_non_W62"]
    return min(current_margin, max(1.0, outside_peak + 0.5))
