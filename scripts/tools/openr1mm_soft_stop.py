# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Observe one private OpenR1MM Ray job using its TensorBoard metrics."""

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


REWARD = "rollout/raw_reward"
KL = "train/mismatch_k3_kl"
GRAD = "train/grad_norm"


def collapse(metrics: dict[str, dict[int, float]]) -> tuple[int, str] | None:
    peak = 0.0
    streak = dict.fromkeys((KL, GRAD, REWARD), 0)
    for step in sorted(metrics.get(GRAD, {})):
        reward = metrics.get(REWARD, {}).get(step)
        if reward is not None and math.isfinite(reward):
            peak = max(peak, reward)
        if step + 1 < 10:
            continue
        bad = {
            KL: metrics.get(KL, {}).get(step, 0) > 0.5,
            GRAD: metrics[GRAD][step] > 50,
            REWARD: reward is not None and peak > 0 and reward < 0.5 * peak,
        }
        for key, hit in bad.items():
            previous = streak[key] if step - 1 in metrics[GRAD] else 0
            streak[key] = previous + 1 if hit else 0
            if streak[key] == 8:
                return step + 1, key
    return None


def main() -> None:
    from scripts.tools.sampling_replay_isolated import checked_state

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    info = json.loads((run / "preflight.json").read_text())
    checked_state(Path(info["instance"]), inside=True)
    job = info["job_id"]
    from ray.job_submission import JobSubmissionClient

    client = JobSubmissionClient("http://127.0.0.1:8265")
    readers = {}
    requested = False
    while str(client.get_job_status(job)) not in ("STOPPED", "FAILED", "SUCCEEDED"):
        metrics = {}
        for folder in {f.parent for f in (run / "tensorboard").rglob("events.out.tfevents.*")}:
            if folder not in readers:
                readers[folder] = EventAccumulator(str(folder), size_guidance={"scalars": 0})
            reader = readers[folder].Reload()
            for tag in (KL, GRAD, REWARD):
                if tag in reader.Tags()["scalars"]:
                    metrics.setdefault(tag, {}).update({e.step: e.value for e in reader.Scalars(tag)})
        trigger = collapse(metrics)
        if trigger and max(metrics[GRAD]) + 1 >= trigger[0] + 4 and not requested:
            reason = dict(trigger_update=trigger[0], reason=trigger[1], observed_update=max(metrics[GRAD]) + 1)
            (run / "early-stop.json").write_text(json.dumps(reason) + "\n")
            subprocess.run(["ray", "job", "stop", "--address", "http://127.0.0.1:8265", job], check=True)
            requested = True
        time.sleep(10)


if __name__ == "__main__":
    main()
