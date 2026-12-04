"""Capture two verified signed-bit replies and their Radeon selector profiles."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import selectors
import subprocess
import time


RESULTS = Path(__file__).resolve().parent
REPLIES = 2
TAIL = "packed-shallow"
SAMPLE_SECONDS = 1.0


def digest(path, release_cache=False):
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if release_cache:
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return checksum


def prepare(binary, export, oracle_path, gpu, release_cache):
    oracle = json.loads(oracle_path.read_text())
    fits = export / "fits.json"
    fits_sha256 = digest(fits)
    baseline = json.loads((RESULTS / "tuned-radeon-fused-moddown.json").read_text())
    verify_baseline = runpy.run_path(str(RESULTS / "verify-radeon-autonomous.py"))["verify_baseline"]
    verify_baseline(oracle, baseline, fits_sha256, REPLIES)

    manifest_path = export / "export.json"
    head = export / "reference" / "client-head.bin"
    if digest(manifest_path) != oracle["export_sha256"] or digest(head) != oracle["client_head_sha256"]:
        raise ValueError("the model manifest or vocabulary head differs from the public oracle")
    blocks = json.loads(manifest_path.read_text())["blocks"]
    if [block["block"] for block in blocks] != list(range(24)):
        raise ValueError("the manifest must cover all 24 model blocks in order")
    command = [str(binary), "-autonomous", "-signed-bit-reply", "-stream-replies", "-block-log-n", "16",
               "-gpu", gpu, "-head", str(head), "-generate", str(REPLIES)]
    for block in blocks:
        index = block["block"]
        name = f"pbd430a-block-{index:02}.bin" if index else "pbd430a-block.bin"
        weights = export / "model" / name
        if digest(weights, release_cache) != block["model_sha256"]:
            raise ValueError(f"model block {index} differs from the export manifest")
        command.extend(("-model", str(weights)))
    return command, oracle, fits, fits_sha256


def evaluator_environment(fits, out):
    mapping = out / "key-mapping"
    mapping.mkdir(mode=0o700)
    env = os.environ.copy()
    for name in ("RADEON_CKKS_MAIN", "RADEON_TEST_AUTONOMOUS_STAGE_FILE", "RADEON_TEST_AUTONOMOUS_SHADOW_FILE",
                 "RADEON_PREFETCH_PROJECTIONS", "RADEON_PROJECTION_CACHE_DIR", "RADEON_SELECTOR_REFRESH_PLAN",
                 "RADEON_STREAM_MAPPED_KEYS", "RADEON_PACK_SEEDED_COEFFICIENTS", "RADEON_PAIR_CHECKPOINTS",
                 "RADEON_SCAN_WINDOW", "RADEON_SCAN_STAGGER"):
        env.pop(name, None)
    env.update(RADEON_GPU_REFRESH="1", RADEON_GPU_MODDOWN="fused", RADEON_MODUP_MODE="combined",
               RADEON_SEEDED_SESSION="packed", RADEON_MAPPED_KEY_COMPONENTS="all",
               RADEON_BOOTSTRAP_KEY_DIR=str(mapping), RADEON_RESIDUAL_KEY_DIR=str(mapping),
               RADEON_TEST_FACTORED_BOOTSTRAP="1", RADEON_COMPACT_TIME_BRANCH="1",
               RADEON_VARIANCE_BIAS_FITS=str(fits),
               RADEON_TRACE_ENCRYPTED_FEEDBACK="1", RADEON_SELECTOR_TAIL=TAIL, RADEON_SELECTOR_REFRESH_PROFILE="1")
    return env


def evaluator_child(pid):
    for children in Path(f"/proc/{pid}/task").glob("*/children"):
        try:
            child_ids = children.read_text().split()
        except OSError:
            continue
        for child in child_ids:
            try:
                args = Path(f"/proc/{child}/cmdline").read_bytes().split(b"\0")
            except OSError:
                continue
            if b"-evaluate" in args[1:]:
                return int(child)
    return None


def process_memory(pid):
    if pid is None:
        return {}
    fields = {"VmRSS": "rss_bytes", "RssAnon": "anonymous_rss_bytes", "VmSwap": "swap_bytes"}
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return {}
    sample = {}
    for line in status.splitlines():
        name, _, value = line.partition(":")
        if name in fields:
            number, unit = value.split()
            if unit == "kB":
                sample[fields[name]] = int(number) * 1024
    return sample


def capture(command, prompt, env, out, gpu_memory=None):
    trace = out / "evaluator.log"
    arrivals, samples = [], []
    evaluator = None
    with (trace.open("wb") as diagnostics,
          (out / "client-replies.jsonl").open("wb") as replies,
          (out / "memory-samples.jsonl").open("w", buffering=1) as memory_log,
          (out / "reply-arrivals.jsonl").open("w", buffering=1) as arrival_log):
        start = time.monotonic()
        with subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=diagnostics) as client:
            client.stdin.write(json.dumps(prompt).encode() + b"\n")
            client.stdin.close()
            pending = b""
            with selectors.DefaultSelector() as selector:
                selector.register(client.stdout, selectors.EVENT_READ)
                while True:
                    available = selector.select(SAMPLE_SECONDS)
                    evaluator = evaluator or evaluator_child(client.pid)
                    sample = {"seconds_from_launch": time.monotonic() - start,
                              "client": process_memory(client.pid), "evaluator": process_memory(evaluator)}
                    if gpu_memory is not None:
                        try:
                            sample["board_vram_bytes"] = int(gpu_memory.read_text())
                        except (OSError, ValueError):
                            pass
                    samples.append(sample)
                    memory_log.write(json.dumps(sample, allow_nan=False) + "\n")
                    if not available:
                        continue
                    chunk = os.read(client.stdout.fileno(), 8192)
                    if not chunk:
                        break
                    pending += chunk
                    while b"\n" in pending:
                        line, pending = pending.split(b"\n", 1)
                        elapsed = time.monotonic() - start
                        replies.write(line + b"\n")
                        replies.flush()
                        selections = sum(record.startswith("Encrypted selection: ")
                                         for record in trace.read_text().splitlines())
                        arrival = {"seconds_from_launch": elapsed, "completed_selections": selections}
                        arrivals.append(arrival)
                        arrival_log.write(json.dumps(arrival, allow_nan=False) + "\n")
            if pending:
                replies.write(pending)
            status = client.wait()
        wall = time.monotonic() - start
    result = {"wall_seconds": wall, "client_exit_code": status, "arrivals": arrivals,
              "trailing_reply_bytes": len(pending), "samples": samples}
    summary = {key: value for key, value in result.items() if key != "samples"}
    (out / "capture.json").write_text(json.dumps({**summary, "samples_recorded": len(samples)},
                                                indent=2, allow_nan=False) + "\n")
    return result


def summarize_memory(samples):
    summary = {}
    for role in ("client", "evaluator"):
        rows = [sample[role] for sample in samples if "rss_bytes" in sample[role]]
        if not rows:
            raise ValueError(f"no memory samples for the {role}")
        summary[role] = {"samples": len(rows), **{
            f"max_sampled_{key}": max((row[key] for row in rows if key in row), default=None)
            for key in ("rss_bytes", "anonymous_rss_bytes", "swap_bytes")}}
    vram = [row["board_vram_bytes"] for row in samples if "board_vram_bytes" in row]
    if vram:
        summary["board_vram"] = {"samples": len(vram), "first_sample_bytes": vram[0], "max_sampled_bytes": max(vram)}
    return summary


def verify_capture(out, capture_report, oracle, fits_sha256):
    if capture_report["client_exit_code"] != 0 or capture_report["trailing_reply_bytes"]:
        raise ValueError("the streamed client failed or left an incomplete reply")
    arrivals = capture_report["arrivals"]
    if [row["completed_selections"] for row in arrivals] != [1, 2]:
        raise ValueError("the client did not stream each reply during its selection step")
    first, second = (row["seconds_from_launch"] for row in arrivals)
    wall = capture_report["wall_seconds"]
    if not 0 < first < second <= wall:
        raise ValueError("the recorded reply times do not fit the client wall time")

    trace = (out / "evaluator.log").read_text()
    replies = (out / "client-replies.jsonl").read_text()
    verify_run = runpy.run_path(str(RESULTS / "verify-radeon-autonomous-renewal.py"))["verify_run"]
    report = verify_run(oracle, fits_sha256, trace, replies, REPLIES, paired=False, selector_tail=TAIL)
    summarize = runpy.run_path(str(RESULTS / "summarize-radeon-autonomous.py"))["summarize_selector_refreshes"]
    profiles = summarize(trace)
    if len(profiles["completed_selectors"]) != REPLIES or profiles["unfinished_selector"]:
        raise ValueError("the run did not finish two complete refresh profiles")
    measured = json.loads((RESULTS / "radeon-shared-sparse-refresh.json").read_text())["pairs_warmup_first"][0]
    for reply in profiles["completed_selectors"]:
        for context, arm in (("wide", "full_width"), ("sparse", "sparse")):
            profile = reply["refreshes"][context]
            work, count = profile["work"], profile["completed"]
            if (work["mod_down_fallbacks"] != 0
                    or work["gpu_products"] != count * measured[arm]["gpu_key_switches"]
                    or work["gpu_mod_downs"] != count * measured[arm]["gpu_mod_downs"]):
                raise ValueError("selector GPU work differs from the factored profile")
    return {**report, "reply_format": "RCB1", "delivery": "streamed", "wall_seconds_including_setup": wall,
            "time_to_first_reply_seconds": first, "time_between_replies_seconds": second - first,
            "selector_refresh_profiles": profiles["completed_selectors"],
            "sampled_memory": summarize_memory(capture_report["samples"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "export", "oracle", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gpu", default="RX 5700 XT")
    parser.add_argument("--gpu-memory-counter", type=Path, help="optional AMDGPU mem_info_vram_used sysfs file")
    parser.add_argument("--release-verified-weights", action="store_true", help="drop clean model pages after checksum reads")
    args = parser.parse_args()
    binary, export, oracle, out = (path.resolve() for path in (args.binary, args.export, args.oracle, args.out))
    try:
        out.mkdir(mode=0o700)
        command, plan, fits, fits_sha256 = prepare(binary, export, oracle, args.gpu, args.release_verified_weights)
        if args.gpu_memory_counter is not None:
            int(args.gpu_memory_counter.read_text())
        binary_sha256 = digest(binary)
        capture_report = capture(command, plan["prompt_token_ids"], evaluator_environment(fits, out), out,
                                 args.gpu_memory_counter)
        result = verify_capture(out, capture_report, plan, fits_sha256)
        if args.gpu_memory_counter is not None and "board_vram" not in result["sampled_memory"]:
            raise ValueError("no board VRAM samples were recorded")
        result.update(device=args.gpu, ring_degree=65536, binary_sha256=binary_sha256,
                      released_verified_weight_cache=args.release_verified_weights)
        pending = out / "result.pending"
        pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        pending.replace(out / "result.json")
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Radeon streamed generation check failed. {error}\n")


if __name__ == "__main__":
    main()
