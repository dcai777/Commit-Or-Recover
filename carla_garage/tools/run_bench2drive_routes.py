#!/usr/bin/env python3
"""Run and validate selected or all Bench2Drive routes.

Run this from the carla_garage directory while CARLA is running:

    python tools/run_bench2drive_routes.py

By default, the script runs the 20 selected routes. Use ``--suite all`` to
run all 220 split Bench2Drive routes, or ``--suite longest6`` to run the
36 Longest6 v2 routes (leaderboard/data/longest6_split).

The script runs routes sequentially because they share one CARLA server and
one Traffic Manager port. Each route receives its own checkpoint, temporal
log directory, and stdout log. Completed routes are skipped automatically;
use ``--force`` to run them again.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class Route:
    split_file: str
    route_id: str
    family: str
    scenario: str


ROUTES = (
    Route("bench2drive_08.xml", "2050", "junction", "SignalizedJunctionRightTurn"),
    Route("bench2drive_10.xml", "2084", "junction", "NonSignalizedJunctionLeftTurn"),
    Route("bench2drive_103.xml", "3936", "junction", "SignalizedJunctionLeftTurn"),
    Route("bench2drive_104.xml", "4183", "junction", "SignalizedJunctionLeftTurn"),
    Route("bench2drive_193.xml", "26458", "junction", "T_Junction"),
    Route("bench2drive_196.xml", "26956", "junction", "SignalizedJunctionRightTurn"),
    Route("bench2drive_206.xml", "28035", "junction", "T_Junction"),
    Route("bench2drive_111.xml", "11715", "lane_merge", "EnterActorFlow"),
    Route("bench2drive_117.xml", "17563", "lane_merge", "SequentialLaneChange"),
    Route("bench2drive_128.xml", "23658", "lane_merge", "HighwayExit"),
    Route("bench2drive_130.xml", "23670", "lane_merge", "HighwayExit"),
    Route("bench2drive_135.xml", "23771", "lane_merge", "MergerIntoSlowTrafficV2"),
    Route("bench2drive_143.xml", "24092", "lane_merge", "MergerIntoSlowTrafficV2"),
    Route("bench2drive_201.xml", "27506", "lane_merge", "EnterActorFlow"),
    Route("bench2drive_01.xml", "1773", "obstacle", "ParkedObstacle"),
    Route("bench2drive_02.xml", "1790", "obstacle", "HazardAtSideLane"),
    Route("bench2drive_06.xml", "1852", "obstacle", "AccidentTwoWays"),
    Route("bench2drive_30.xml", "2509", "obstacle", "ConstructionObstacle"),
    Route("bench2drive_155.xml", "24367", "obstacle", "ConstructionObstacle"),
    Route("bench2drive_156.xml", "24757", "obstacle", "ParkedObstacle"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=("selected", "all", "longest6"),
        default="selected",
        help="Run the selected 20 routes, all 220 Bench2Drive routes, or the 36 Longest6 v2 routes.",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=Path("pretrained_models/project_tfpp"))
    parser.add_argument("--traffic-manager-seed", type=int, default=100)
    parser.add_argument("--port", type=int, default=2000, help="CARLA RPC port.")
    parser.add_argument(
        "--leaderboard",
        choices=("bench2drive", "garage"),
        default="bench2drive",
        help="bench2drive: Bench2Drive leaderboard + scenario_runner (starts its own CARLA per route; "
             "required for Bench2Drive-only scenarios). garage: carla_garage local evaluator "
             "(needs a running CARLA server on --port).",
    )
    parser.add_argument("--gpu-rank", type=int, default=0, help="GPU for CARLA (Bench2Drive evaluator).")
    parser.add_argument("--traffic-manager-port", type=int, default=8000)
    parser.add_argument("--timeout", type=float, default=600.0, help="CARLA client timeout (s).")
    parser.add_argument("--stall-timeout", type=float, default=900.0,
                        help="Kill a route whose stdout and temporal log stop growing for this long (s); 0 disables.")
    parser.add_argument(
        "--worker-id",
        type=str,
        default=None,
        help="Enable a shared work queue: each route is claimed by one worker via an atomic "
             "lock in <output>/claims. Use '<slurm_job_id>_<k>' so stale claims of dead jobs "
             "can be taken over.",
    )
    parser.add_argument(
        "--shard",
        type=str,
        default=None,
        help="Run only shard i of n routes, written as i/n (0-based), for parallel jobs.",
    )
    parser.add_argument("--debug", type=int, default=1)
    parser.add_argument("--only", nargs="+", default=None, help="Run only these route ids.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun routes even when a valid checkpoint and temporal log already exist.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop after the first evaluator or validation failure.",
    )
    return parser.parse_args()


SUITE_SPLITS = {
    "selected": ("bench2drive_split", None),
    "all": ("bench2drive_split", 220),
    "longest6": ("longest6_split", 36),
}


def discover_all_routes(root: Path, suite: str = "all") -> tuple[Route, ...]:
    """Build a route manifest from the one-route split XML files of a suite."""
    split_name, expected = SUITE_SPLITS[suite]
    split_dir = root / "leaderboard" / "data" / split_name
    routes = []
    for route_xml in sorted(split_dir.glob("*.xml")):
        xml_root = ET.parse(route_xml).getroot()
        route_nodes = xml_root.findall("route")
        if len(route_nodes) != 1:
            raise ValueError(f"Expected one route in {route_xml}, found {len(route_nodes)}")
        route_node = route_nodes[0]
        scenario_types = sorted({
            node.attrib.get("type", "unknown")
            for node in route_node.findall("./scenarios/scenario")
        })
        routes.append(Route(
            route_xml.name,
            route_node.attrib["id"],
            suite,
            ",".join(scenario_types) or "none",
        ))
    if len(routes) != expected:
        raise ValueError(f"Expected {expected} split routes in {split_dir}, found {len(routes)}")
    return tuple(routes)


def load_route_record(checkpoint_path: Path, route_id: str) -> dict | None:
    if not checkpoint_path.exists():
        return None
    try:
        data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    records = data.get("_checkpoint", {}).get("records", [])
    for record in records:
        if str(record.get("route_id")) == route_id:
            return record
    return records[-1] if len(records) == 1 else None


INFRA_FAILURES = ("Simulation crashed", "Agent couldn't be set up", "Agent crashed",
                  "Agent's sensors were invalid")


def record_is_infra_failure(record: dict | None) -> bool:
    """True when the run ended for infrastructure reasons, not because of the driving policy."""
    return record is None or any(msg in str(record.get("status", "")) for msg in INFRA_FAILURES)


def validate_log(root: Path, log_dir: Path) -> tuple[bool, str]:
    logs = sorted(log_dir.glob("*.jsonl")) if log_dir.exists() else []
    if len(logs) != 1:
        return False, f"expected one JSONL file, found {len(logs)}"

    validator = root / "tools" / "validate_temporal_logs.py"
    result = subprocess.run(
        [sys.executable, str(validator), str(log_dir)],
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return False, result.stdout.strip().splitlines()[-1] if result.stdout.strip() else "validator failed"
    return True, result.stdout.strip().splitlines()[-1]


def route_is_complete(root: Path, route: Route, output: Path) -> tuple[bool, str]:
    """Return true only when both the evaluator result and temporal log validate."""
    checkpoint_path = output / "checkpoints" / f"{route.route_id}.json"
    record = load_route_record(checkpoint_path, route.route_id)
    if record_is_infra_failure(record):
        return False, f"no valid result ({record.get('status') if record else 'missing'})"
    log_valid, log_message = validate_log(root, output / "logs" / route.route_id)
    if not log_valid:
        return False, f"temporal log incomplete: {log_message}"
    return True, "existing checkpoint and temporal log are valid"


def _job_alive(owner: str) -> bool:
    """A claim owner '<jobid>_<k>' is alive while its Slurm job is still queued/running."""
    job_id = owner.split("_")[0]
    if not job_id.isdigit():
        return True
    try:
        out = subprocess.run(["squeue", "-h", "-j", job_id, "-o", "%T"], stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True, timeout=30, check=False).stdout
    except (OSError, subprocess.TimeoutExpired):
        return True  # be conservative: never steal when unsure
    return bool(out.strip())


MAX_ROUTE_ATTEMPTS = 3


def route_attempts(output: Path, route_id: str) -> int:
    path = output / "claims" / f"{route_id}.attempts"
    return int(path.read_text()) if path.exists() else 0


def release_claim(output: Path, route_id: str, worker_id: str, failed: bool) -> None:
    """Give a failed route back to the queue (other workers/GPUs may succeed) and count the attempt."""
    if failed:
        path = output / "claims" / f"{route_id}.attempts"
        path.write_text(str(route_attempts(output, route_id) + 1))
    claim = output / "claims" / route_id
    owner = claim / "owner"
    if owner.exists() and owner.read_text().strip() == worker_id:
        owner.unlink()
        claim.rmdir()


def try_claim(output: Path, route_id: str, worker_id: str) -> bool:
    claim = output / "claims" / route_id
    claim.parent.mkdir(parents=True, exist_ok=True)
    if route_attempts(output, route_id) >= MAX_ROUTE_ATTEMPTS:
        return False
    try:
        claim.mkdir()
    except FileExistsError:
        owner_file = claim / "owner"
        owner = owner_file.read_text().strip() if owner_file.exists() else ""
        if owner == worker_id:
            return True
        if owner and _job_alive(owner):
            return False
        print(f"taking over stale claim on {route_id} from {owner or 'unknown'}")
    (claim / "owner").write_text(worker_id)
    return True


def run_route(root: Path, route: Route, args: argparse.Namespace) -> tuple[int, dict | None, bool, str]:
    output = args.output
    checkpoint_path = output / "checkpoints" / f"{route.route_id}.json"
    debug_checkpoint = output / "checkpoints" / f"{route.route_id}_live.txt"
    log_dir = output / "logs" / route.route_id
    stdout_path = output / "stdout" / f"{route.route_id}.log"
    route_xml = root / "leaderboard" / "data" / SUITE_SPLITS[args.suite][0] / route.split_file

    bench2drive = args.leaderboard == "bench2drive"
    lb_root = root / "Bench2Drive" / "leaderboard" if bench2drive else root / "leaderboard"
    sr_root = root / "Bench2Drive" / "scenario_runner" if bench2drive else root / "scenario_runner"
    evaluator = "leaderboard_evaluator.py" if bench2drive else "leaderboard_evaluator_local.py"
    command = [
        sys.executable,
        str(lb_root / "leaderboard" / evaluator),
        "--routes", str(route_xml),
        "--agent", str(root / "team_code" / "sensor_agent.py"),
        "--agent-config", str(root / args.checkpoint),
        "--checkpoint", str(checkpoint_path),
        "--debug-checkpoint", str(debug_checkpoint),
        "--traffic-manager-seed", str(args.traffic_manager_seed),
        "--port", str(args.port),
        "--traffic-manager-port", str(args.traffic_manager_port),
        "--timeout", str(args.timeout),
        "--debug", str(args.debug),
    ]
    if bench2drive:
        # The Bench2Drive evaluator starts (and kills) its own CARLA server per route.
        command += ["--gpu-rank", str(args.gpu_rank)]

    log_dir.mkdir(parents=True, exist_ok=True)
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    if not args.dry_run:
        # A rerun (e.g. after a CARLA crash) must not leave a stale second log behind.
        for stale in [*log_dir.glob("*.jsonl"), *log_dir.glob("events_*.json"), checkpoint_path, debug_checkpoint]:
            stale.unlink(missing_ok=True)
    environment = os.environ.copy()
    environment["TEMPORAL_LOG_DIR"] = str(log_dir.resolve())
    # Use the matching leaderboard + scenario_runner (Bench2Drive-only scenarios such as
    # T_Junction and SequentialLaneChange exist only in Bench2Drive/scenario_runner).
    carla_api = Path(environment.get("CARLA_ROOT", root / "carla")) / "PythonAPI" / "carla"
    environment["SCENARIO_RUNNER_ROOT"] = str(sr_root)
    environment["LEADERBOARD_ROOT"] = str(lb_root)
    environment["PYTHONPATH"] = os.pathsep.join(
        str(p) for p in (carla_api, sr_root, lb_root, root / "team_code", root))
    environment["IS_BENCH2DRIVE"] = "True" if bench2drive else "False"
    if bench2drive:
        environment["WORK_DIR"] = str(root / "Bench2Drive")  # evaluator reads $WORK_DIR/leaderboard/data/weather.xml

    if args.dry_run:
        print("DRY RUN:", " ".join(command))
        return 0, None, False, "dry run"

    with stdout_path.open("w", encoding="utf-8") as stream:
        returncode = _run_with_watchdog(command, root, environment, stream, [log_dir],
                                        args.stall_timeout, route.route_id, args.port)

    record = load_route_record(checkpoint_path, route.route_id)
    valid, validation_message = validate_log(root, log_dir)
    return returncode, record, valid, validation_message


def _latest_mtime(paths: list[Path]) -> float:
    latest = 0.0
    for path in paths:
        for item in ([*path.iterdir()] if path.is_dir() else [path]):
            try:
                latest = max(latest, item.stat().st_mtime)
            except OSError:
                pass
    return latest


def _run_with_watchdog(command, cwd, env, stream, watched: list[Path], stall_timeout: float, route_id: str,
                       carla_port: int) -> int:
    """Run the evaluator; kill it if the per-step temporal log stops growing for stall_timeout s.

    Seen on coe-hpc3: CARLA dies mid-route (zombie CarlaUE4.sh) and the Bench2Drive evaluator
    then waits forever instead of failing, which holds the route claim for hours.
    """
    started = time.time()
    process = subprocess.Popen(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                               start_new_session=True)
    while process.poll() is None:
        time.sleep(30)
        last_activity = max(started, _latest_mtime(watched))
        if stall_timeout > 0 and time.time() - last_activity > stall_timeout:
            print(f"{route_id}: no progress for {stall_timeout:.0f}s; killing evaluator", flush=True)
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            # The evaluator's CARLA server may live in its own session; match it by RPC port.
            subprocess.run(["pkill", "-KILL", "-u", str(os.getuid()), "-f", "--", f"-carla-rpc-port={carla_port}( |$)"],
                           check=False)
            process.wait()
            return -9
    return process.returncode


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.output is None:
        args.output = Path({"all": "results/bench2drive_all", "longest6": "results/longest6_v2"}.get(
            args.suite, "results/bench2drive_selected"))
    args.output = args.output if args.output.is_absolute() else root / args.output

    routes = ROUTES if args.suite == "selected" else discover_all_routes(root, args.suite)
    if args.only:
        routes = tuple(route for route in routes if route.route_id in set(args.only))
    if args.shard:
        shard_index, shard_count = (int(value) for value in args.shard.split("/"))
        routes = routes[shard_index::shard_count]

    for subdir in ("checkpoints", "logs", "stdout"):
        (args.output / subdir).mkdir(parents=True, exist_ok=True)

    failures = 0
    print(f"Running {len(routes)} routes ({args.suite} suite); output: {args.output}")
    print("route_id\tfamily\tscenario\tstatus\tcompletion\tlog")

    for route in routes:
        checkpoint_path = args.output / "checkpoints" / f"{route.route_id}.json"
        log_dir = args.output / "logs" / route.route_id

        if not args.force and not args.dry_run and not args.validate_only:
            complete, existing_message = route_is_complete(root, route, args.output)
            if complete:
                record = load_route_record(checkpoint_path, route.route_id)
                status = record.get("status", "NO_RESULT") if record else "NO_RESULT"
                completion = record.get("scores", {}).get("score_route", "-") if record else "-"
                print(f"{route.route_id}\t{route.family}\t{route.scenario}\tSKIPPED ({status})\t{completion}\t{existing_message}")
                continue
            if args.worker_id and not try_claim(args.output, route.route_id, args.worker_id):
                continue

        if args.validate_only:
            return_code = 0
            record = load_route_record(checkpoint_path, route.route_id)
            log_valid, log_message = validate_log(root, log_dir)
        else:
            return_code, record, log_valid, log_message = run_route(root, route, args)

        status = record.get("status", "NO_RESULT") if record else "NO_RESULT"
        completion = record.get("scores", {}).get("score_route", "-") if record else "-"
        failed_run = return_code != 0 or record_is_infra_failure(record) or not log_valid
        if failed_run:
            failures += 1
        if args.worker_id and not args.validate_only and failed_run:
            release_claim(args.output, route.route_id, args.worker_id, failed=True)
        print(f"{route.route_id}\t{route.family}\t{route.scenario}\t{status}\t{completion}\t{log_message}")

        if failures and args.stop_on_error:
            break

    print(f"\nFinished with {failures} route(s) needing attention.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
