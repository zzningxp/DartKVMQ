"""Small GPU queue watchdog: run queued tasks when a GPU stays idle.

Manifest: {"tasks":[{"name", "gpu", "command", "log", "done"?}]}.
Each task starts only after its GPU has had no compute process for
IDLE_POLLS consecutive checks. This deliberately uses GPU occupancy, not
PID/command-line matching, so shell wrappers and per-sample gaps cannot
trigger false starts.

The manifest is re-read every poll, so tasks can be appended while the
watchdog runs. `--keep-alive` keeps the loop running after the queue
empties (use it for long unattended stretches). A task whose `done`
marker exists is never started again, which makes watchdog restarts safe.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "configs" / "gpu_watchdog.json"


def gpu_busy(gpu: int) -> bool:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
         "--format=csv,noheader"], text=True)
    uuids = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        text=True)
    target = None
    for line in uuids.splitlines():
        idx, uuid = [x.strip() for x in line.split(",", 1)]
        if int(idx) == gpu:
            target = uuid
            break
    return any(line.startswith(target + ",") for line in out.splitlines())


def task_ready(task: dict) -> bool:
    """Only start once required inputs and result counts actually exist."""
    for name in task.get("required_files", []):
        if not (ROOT / name).exists():
            return False
    path = task.get("result_file")
    if not path:
        return True
    path = ROOT / path
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text())
        return len(data) >= int(task.get("required_records", 1))
    except (OSError, ValueError, TypeError):
        return False


def load_tasks(manifest: Path) -> list[dict]:
    return json.loads(manifest.read_text())["tasks"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--poll", type=int, default=60)
    ap.add_argument("--idle-polls", type=int, default=3)
    ap.add_argument("--keep-alive", action="store_true")
    args = ap.parse_args()
    manifest = Path(args.manifest)
    tasks = load_tasks(manifest)
    pending = [t for t in tasks if not t.get("done")
               or not (ROOT / t["done"]).exists()]
    running = {}             # name -> (task, Popen, logfile)
    idle: dict[int, int] = {}
    known = {t["name"] for t in tasks}
    started = {t["name"] for t in tasks if t not in pending}

    while pending or running or args.keep_alive:
        # pick up tasks appended to the manifest since the last poll
        try:
            for task in load_tasks(manifest):
                if task["name"] in known:
                    continue
                known.add(task["name"])
                if task.get("done") and (ROOT / task["done"]).exists():
                    started.add(task["name"])
                else:
                    pending.append(task)
        except (OSError, ValueError, KeyError):
            pass

        for task, proc, log in list(running.values()):
            if proc.poll() is not None:
                print(f"[watchdog] {task['name']} exited {proc.returncode}",
                      flush=True)
                log.close()
                done = task.get("done")
                if done:
                    path = Path(done)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(str(proc.returncode))
                del running[task["name"]]

        for task in list(pending):
            if not task_ready(task):
                continue
            gpu = int(task["gpu"])
            if gpu_busy(gpu):
                idle[gpu] = 0
                continue
            idle[gpu] = idle.get(gpu, 0) + 1
            if idle[gpu] < args.idle_polls:
                continue
            if task["name"] in started:
                pending.remove(task)
                continue
            log_path = ROOT / task["log"]
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log = open(log_path, "a", buffering=1)
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            proc = subprocess.Popen(task["command"], cwd=ROOT, shell=True,
                                    env=env, stdout=log,
                                    stderr=subprocess.STDOUT,
                                    start_new_session=True)
            running[task["name"]] = (task, proc, log)
            started.add(task["name"])
            pending.remove(task)
            idle[gpu] = 0
            print(f"[watchdog] started {task['name']} on GPU{gpu}: "
                  f"{task['command']}", flush=True)
        time.sleep(args.poll)

    print("[watchdog] all tasks finished", flush=True)


if __name__ == "__main__":
    main()
