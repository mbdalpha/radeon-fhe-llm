"""Capture two verified signed-bit replies and their Radeon selector profiles."""

import argparse
from dataclasses import dataclass
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import selectors
import shlex
import shutil
import stat
import subprocess
import time


RESULTS = Path(__file__).resolve().parent
REPLIES = 2
TAIL = "packed-shallow"
SAMPLE_SECONDS = 1.0
ISOLATED_EVALUATOR = "/public/radeon-ckks"
# Host giant-step modulus-down conversions per evaluated position: four compact
# projections of 32 groups each convert both components of every rotated group
# (stock) or only their shared sum (shared).
PROJECTION_MODDOWN_CONVERSIONS = {"stock": 4 * 31 * 2, "shared": 4 * 2}
PROJECTION_MODDOWN_MODE = "Projection modulus-down mode: "
PROJECTION_MODDOWN_RECORD = re.compile(r"Projection modulus-down: block (\d+), (\d+) samples, (\d+) conversions")


def digest(path, release_cache=False):
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if release_cache:
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return checksum


def prepare(binary, export, oracle_path, gpu, release_cache, *, small_channel_ring=False, compact_residual_keys=False):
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
    if small_channel_ring:
        command.append("-small-channel-ring")
    if compact_residual_keys:
        command.append("-compact-residual-keys")
    for block in blocks:
        index = block["block"]
        name = f"pbd430a-block-{index:02}.bin" if index else "pbd430a-block.bin"
        weights = export / "model" / name
        if digest(weights, release_cache) != block["model_sha256"]:
            raise ValueError(f"model block {index} differs from the export manifest")
        command.extend(("-model", str(weights)))
    return command, oracle, fits, fits_sha256


def evaluator_environment(fits, out, lazy_refresh_cache_mib=None, *, stream_mapped_keys=False, pin_offsets=None,
                          file_backed_refresh_cache=False, stream_generated_client_keys=False,
                          projection_moddown=None):
    mapping = out / "key-mapping"
    mapping.mkdir(mode=0o700)
    env = os.environ.copy()
    for name in ("RADEON_CKKS_MAIN", "RADEON_TEST_AUTONOMOUS_STAGE_FILE", "RADEON_TEST_AUTONOMOUS_SHADOW_FILE",
                 "RADEON_PREFETCH_PROJECTIONS", "RADEON_PROJECTION_CACHE_DIR", "RADEON_SELECTOR_REFRESH_PLAN",
                 "RADEON_STREAM_MAPPED_KEYS", "RADEON_PACK_SEEDED_COEFFICIENTS", "RADEON_PAIR_CHECKPOINTS",
                 "RADEON_SCAN_WINDOW", "RADEON_SCAN_STAGGER", "RADEON_SCAN_STATIC_PROJECTION",
                 "RADEON_COMPACT_PROJECTION_CACHE_DIR", "RADEON_LAZY_REFRESH_CACHE_MIB",
                 "RADEON_LAZY_REFRESH_PIN_ROTATIONS", "RADEON_FILE_BACKED_REFRESH_CACHE",
                 "RADEON_STREAM_GENERATED_CLIENT_KEYS", "RADEON_PROJECTION_MODDOWN"):
        env.pop(name, None)
    env.update(RADEON_GPU_REFRESH="1", RADEON_GPU_MODDOWN="fused", RADEON_MODUP_MODE="combined",
               RADEON_SEEDED_SESSION="packed", RADEON_MAPPED_KEY_COMPONENTS="all",
               RADEON_BOOTSTRAP_KEY_DIR=str(mapping), RADEON_RESIDUAL_KEY_DIR=str(mapping),
               RADEON_TEST_FACTORED_BOOTSTRAP="1", RADEON_COMPACT_TIME_BRANCH="1",
               RADEON_VARIANCE_BIAS_FITS=str(fits),
               RADEON_TRACE_ENCRYPTED_FEEDBACK="1", RADEON_SELECTOR_TAIL=TAIL, RADEON_SELECTOR_REFRESH_PROFILE="1")
    if lazy_refresh_cache_mib is not None:
        env["RADEON_LAZY_REFRESH_CACHE_MIB"] = str(lazy_refresh_cache_mib)
    if file_backed_refresh_cache:
        env["RADEON_FILE_BACKED_REFRESH_CACHE"] = "1"
    if stream_mapped_keys:
        env["RADEON_STREAM_MAPPED_KEYS"] = "1"
    if stream_generated_client_keys:
        env["RADEON_STREAM_GENERATED_CLIENT_KEYS"] = "1"
    if pin_offsets is not None:
        env["RADEON_LAZY_REFRESH_PIN_ROTATIONS"] = pin_offsets
    if projection_moddown is not None:
        env["RADEON_PROJECTION_MODDOWN"] = projection_moddown
    return env


def stage_isolated_evaluator(command, fits, env, out, render):
    if re.fullmatch(r"/dev/dri/renderD[0-9]+", str(render)) is None or not stat.S_ISCHR(render.stat().st_mode):
        raise ValueError("isolation requires a DRM render device")
    vendor = Path(env.get("OCL_ICD_VENDORS", "")).resolve()
    if not vendor.is_relative_to(Path("/nix/store")) or not (vendor / "rusticl.icd").is_file():
        raise ValueError("isolation requires OCL_ICD_VENDORS to point to a Rusticl directory in the Nix store")
    bash = Path(shutil.which("bash") or "").resolve()
    if not bash.is_relative_to(Path("/nix/store")) or not bash.is_file():
        raise ValueError("isolation requires bash in the Nix store")

    public = out / "public"
    model = public / "model"
    sandbox = out / "sandbox"
    model.mkdir(parents=True, mode=0o700)
    sandbox.mkdir(mode=0o700)
    binary = Path(command[0])
    head = Path(command[command.index("-head") + 1])
    gpu = command[command.index("-gpu") + 1]
    model_start = command.index("-model")
    weights = [Path(path) for path in command[model_start + 1::2]]
    for source, target in [(binary, public / "radeon-ckks"), (head, public / "client-head.bin"),
                           (fits, public / "fits.json"), *((path, model / path.name) for path in weights)]:
        try:
            os.link(source.resolve(strict=True), target)
        except OSError as error:
            if error.errno != errno.EXDEV:
                raise
            shutil.copy2(source, target)
    shutil.copyfile(RESULTS / "radeon-isolated-worker.sh", public / "worker.sh")
    (public / "read-only-marker").touch()
    private_marker = out / "client-only-marker"
    private_marker.touch(mode=0o600)

    forwarded = ("GOMAXPROCS", "GOMEMLIMIT", "RADEON_GPU_REFRESH", "RADEON_GPU_MODDOWN", "RADEON_MODUP_MODE",
                 "RADEON_TEST_FACTORED_BOOTSTRAP", "RADEON_COMPACT_TIME_BRANCH", "RADEON_MAPPED_KEY_COMPONENTS",
                 "RADEON_TRACE_ENCRYPTED_FEEDBACK", "RADEON_SELECTOR_TAIL", "RADEON_SELECTOR_REFRESH_PROFILE",
                 "RADEON_STREAM_MAPPED_KEYS", "RADEON_LAZY_REFRESH_CACHE_MIB", "RADEON_LAZY_REFRESH_PIN_ROTATIONS",
                 "RADEON_FILE_BACKED_REFRESH_CACHE", "RADEON_PROJECTION_MODDOWN")
    worker_env = {name: env[name] for name in forwarded if name in env}
    worker_env.update(OCL_ICD_VENDORS=str(vendor), RUSTICL_ENABLE="radeonsi",
                      RADEON_VARIANCE_BIAS_FITS="/public/fits.json",
                      RADEON_BOOTSTRAP_KEY_DIR="/scratch", RADEON_RESIDUAL_KEY_DIR="/scratch")
    evaluate = [ISOLATED_EVALUATOR, "-evaluate", "-autonomous", "-block-log-n", "16", "-gpu", gpu,
                "-head", "/public/client-head.bin"]
    for path in weights:
        evaluate.extend(("-model", f"/public/model/{path.name}"))
    exports = "\n".join(f"export {name}={shlex.quote(value)}" for name, value in worker_env.items())
    (public / "start-evaluator.sh").write_text(f"set -euo pipefail\n{exports}\nexec {shlex.join(evaluate)}\n")

    launcher = out / "isolated-launcher"
    sandbox_command = shlex.join([str(bash), str(RESULTS / "radeon-local-evaluator-sandbox.sh"),
                                  str(public), str(sandbox), "--", str(bash), "/public/worker.sh"])
    worker_command = shlex.join(["--", str(bash), "/public/start-evaluator.sh"])
    launcher.write_text(
        f"#!{bash}\nset -euo pipefail\n"
        "readlink_tool=$(command -v readlink)\n"
        'if [[ $readlink_tool != /nix/store/* ]]; then readlink_tool=$(readlink -- "$readlink_tool"); fi\n'
        'client_net=$("$readlink_tool" "/proc/$PPID/ns/net")\n'
        f"export RADEON_SANDBOX_RENDER_NODE={shlex.quote(str(render))}\n"
        f'exec {sandbox_command} "$PPID" {shlex.quote(str(private_marker))} "$client_net" '
        f'"$readlink_tool" {worker_command}\n'
    )
    launcher.chmod(0o700)
    env["RADEON_TEST_CLIENT_ONLY"] = "1"
    return [*command[:model_start], "-evaluator-launcher", str(launcher)]


def evaluator_child(pid, isolated=False):
    pending = [pid]
    seen = {pid}
    while pending:
        for children in Path(f"/proc/{pending.pop()}/task").glob("*/children"):
            try:
                child_ids = children.read_text().split()
            except OSError:
                continue
            for child in map(int, child_ids):
                if child in seen:
                    continue
                seen.add(child)
                try:
                    args = Path(f"/proc/{child}/cmdline").read_bytes().split(b"\0")
                except OSError:
                    continue
                if b"-evaluate" in args[1:] and (not isolated or args[0] == os.fsencode(ISOLATED_EVALUATOR)):
                    return child
                if isolated:
                    pending.append(child)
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


def capture(command, prompt, env, out, gpu_memory=None, *, isolated=False):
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
                    evaluator = evaluator or evaluator_child(client.pid, isolated)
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


def verify_selector_profiles(trace, count):
    summarize = runpy.run_path(str(RESULTS / "summarize-radeon-autonomous.py"))["summarize_selector_refreshes"]
    profiles = summarize(trace)
    if len(profiles["completed_selectors"]) != count or profiles["unfinished_selector"]:
        raise ValueError(f"expected {count} complete selector refresh profiles")
    measured = json.loads((RESULTS / "radeon-shared-sparse-refresh.json").read_text())["pairs_warmup_first"][0]
    for reply in profiles["completed_selectors"]:
        for context, arm in (("wide", "full_width"), ("sparse", "sparse")):
            profile = reply["refreshes"][context]
            work, refreshes = profile["work"], profile["completed"]
            if (work["mod_down_fallbacks"] != 0
                    or work["gpu_products"] != refreshes * measured[arm]["gpu_key_switches"]
                    or work["gpu_mod_downs"] != refreshes * measured[arm]["gpu_mod_downs"]):
                raise ValueError("selector GPU work differs from the factored profile")
    return profiles["completed_selectors"]


def verify_refresh_key_storage(trace, lazy_refresh_cache_mib, *, complete, stream_mapped_keys=False, pin_offsets=None,
                               file_backed_refresh_cache=False):
    lines = trace.splitlines()
    stream_record = "Radeon evaluation keys received directly into mappings"
    if lines.count(stream_record) != int(stream_mapped_keys):
        raise ValueError("evaluator key reception differs from the requested mapping mode")
    pin_prefix = "Radeon seeded refresh pinned rotations: "
    expected_pins = [pin_prefix + pin_offsets] if pin_offsets is not None else []
    if [line for line in lines if line.startswith(pin_prefix)] != expected_pins:
        raise ValueError("evaluator pinned rotations differ from the requested offsets")
    report = {"streamed_key_mapping": True} if stream_mapped_keys else {}
    mapping = [line for line in lines if line.startswith("Radeon mapped received refresh keys:")]
    rotations = [line for line in lines if line.startswith("Radeon seeded refresh rotations:")]
    generated = [line for line in lines if line.startswith("Radeon mapped generated refresh rotations:")]
    entries = [line for line in lines if line.startswith("Radeon mapped refresh rotation entries:")]
    if not file_backed_refresh_cache and (generated or entries):
        raise ValueError("unexpected file-backed refresh key storage")
    if lazy_refresh_cache_mib is None and not file_backed_refresh_cache:
        if mapping or rotations:
            raise ValueError("unexpected lazy refresh key storage")
        return report
    eager_bytes = json.loads((RESULTS / "radeon-autonomous-wire-budget.json").read_text())[
        "autonomous"]["refresh_coefficient_mapping_bytes"]
    budget = 0 if file_backed_refresh_cache else lazy_refresh_cache_mib << 20
    expected_mapping = (f"Radeon mapped received refresh keys: {eager_bytes // 2} bytes; "
                        f"rotation cache budget {budget} bytes")
    if mapping != [expected_mapping] or any(line.startswith("Radeon mapped refresh keys:") for line in lines):
        raise ValueError("the evaluator did not map only the received refresh-key coefficients at the requested budget")
    storage = {"mapped_received_bytes": eager_bytes // 2, "rotation_cache_budget_bytes": budget}
    if pin_offsets is not None:
        storage["pinned_rotation_offsets"] = list(map(int, pin_offsets.split(",")))
    if file_backed_refresh_cache:
        generated_bytes = (re.fullmatch(r"Radeon mapped generated refresh rotations: (\d+) bytes", generated[0])
                           if len(generated) == 1 else None)
        if generated_bytes is None or not 0 < int(generated_bytes[1]) < storage["mapped_received_bytes"]:
            raise ValueError("the evaluator did not report a valid generated rotation mapping")
        storage.update(file_backed=True, mapped_generated_rotation_bytes=int(generated_bytes[1]))
    if complete:
        counts = re.fullmatch(r"Radeon seeded refresh rotations: (\d+) expansions, (\d+) hits, (\d+) retained bytes",
                              rotations[0]) if len(rotations) == 1 else None
        if counts is None:
            raise ValueError("the evaluator did not report final lazy rotation counters")
        expansions, hits, retained = map(int, counts.groups())
        if expansions == 0 or retained > budget or (budget == 0 and hits and not file_backed_refresh_cache):
            raise ValueError("the evaluator reported invalid lazy rotation counters")
        storage.update(rotation_expansions=expansions, rotation_cache_hits=hits, retained_rotation_bytes=retained)
        if file_backed_refresh_cache:
            entry_count = (re.fullmatch(r"Radeon mapped refresh rotation entries: (\d+)", entries[0])
                           if len(entries) == 1 else None)
            if entry_count is None or int(entry_count[1]) != expansions or hits == 0:
                raise ValueError("the evaluator did not reuse each mapped rotation after its first expansion")
            storage["mapped_rotation_entries"] = int(entry_count[1])
    return {**report, "lazy_refresh_keys": storage}


def verify_isolation(trace, isolated):
    if not isolated:
        return {}
    verify_boundary = runpy.run_path(str(RESULTS / "verify-radeon-isolated-generation.py"))["verify_boundary"]
    return verify_boundary(trace)


def verify_seeded_client_writer(trace, streamed, *, ready):
    lines = trace.splitlines()
    records = [(i, line) for i, line in enumerate(lines) if line.startswith("Seeded streamed startup:")]
    if not streamed:
        if records:
            raise ValueError("unexpected streamed client key generation")
        return {}
    if not ready and not records:
        return {}
    requests = [i for i, line in enumerate(lines) if line.startswith("Seeded request:")]
    first_block = next((i for i, line in enumerate(lines) if line.startswith("Evaluated encrypted block ")), len(lines))
    if (len(records) != 1 or len(requests) != 1 or not requests[0] < records[0][0] < first_block
            or any(line.startswith("Seeded startup:") for line in lines)):
        raise ValueError("expected one streamed client key startup record after enrollment and before evaluation")
    match = re.fullmatch(r"Seeded streamed startup: residual generate and write (\S+), "
                         r"refresh generate and write (\S+), prompt and flush (\S+)", records[0][1])
    if match is None:
        raise ValueError("invalid streamed client key startup record")
    seconds = runpy.run_path(str(RESULTS / "verify-full-radeon.py"))["seconds"]
    residual, refresh, prompt = map(seconds, match.groups())
    if not all(map(math.isfinite, (residual, refresh, prompt))):
        raise ValueError("invalid streamed client key startup duration")
    return {"streamed_client_key_generation": {"residual_generate_and_write_seconds": residual,
                                               "refresh_generate_and_write_seconds": refresh,
                                               "prompt_and_flush_seconds": prompt}}


@dataclass
class BlockApplication:
    block: int
    width: int
    samples: int = 1
    conversions: int | None = None

    @property
    def finished(self):
        return self.samples == self.width


def verify_projection_moddown(lines, mode, *, complete):
    """Pair each completed model block application with the conversion aggregate that must follow it."""
    if mode is None:
        if any(line.startswith("Projection modulus-down") for line in lines):
            raise ValueError("unexpected projection modulus-down records")
        return {}
    block_record = runpy.run_path(str(RESULTS / "verify-radeon-autonomous-renewal.py"))["BLOCK_RECORD"]
    per_position = PROJECTION_MODDOWN_CONVERSIONS[mode]
    mode_recorded = False
    applications = []
    for line in lines:
        current = applications[-1] if applications else None
        if line.startswith(PROJECTION_MODDOWN_MODE):
            if mode_recorded or applications or line != PROJECTION_MODDOWN_MODE + mode:
                raise ValueError("the projection modulus-down mode is repeated, late or differs from the request")
            mode_recorded = True
        elif line.startswith("Projection modulus-down"):
            match = PROJECTION_MODDOWN_RECORD.fullmatch(line)
            if match is None:
                raise ValueError("invalid projection modulus-down record")
            block, samples, conversions = map(int, match.groups())
            if (current is None or current.conversions is not None or not current.finished
                    or (block, samples) != (current.block, current.width) or conversions != samples * per_position):
                raise ValueError("a projection modulus-down aggregate does not match its preceding completed block")
            current.conversions = conversions
        elif match := block_record.fullmatch(line):
            block, sample, width, _ = map(int, match.groups())
            if not mode_recorded:
                raise ValueError("model block work precedes the projection modulus-down mode")
            if current is not None and not current.finished:
                if (block, sample, width) != (current.block, current.samples + 1, current.width):
                    raise ValueError("an encrypted block application is interrupted")
                current.samples = sample
            elif current is not None and current.conversions is None:
                raise ValueError("a completed block has no projection modulus-down aggregate")
            elif sample != 1 or width < 1:
                raise ValueError("an encrypted block application does not start at its first sample")
            else:
                applications.append(BlockApplication(block, width))
        elif line.startswith(("Encrypted vocabulary: ", "Encrypted selection: ")):
            if current is not None and current.conversions is None:
                raise ValueError("vocabulary work precedes the last block's projection modulus-down aggregate")
    verified = [application for application in applications if application.conversions is not None]
    if complete and (not mode_recorded or len(verified) != len(applications)):
        raise ValueError("the capture lacks projection modulus-down records for its block work")
    positions = sum(application.width for application in verified)
    report = {"mode": mode, "mode_recorded": mode_recorded, "verified_block_applications": len(verified),
              "evaluated_block_positions": positions,
              "host_giant_step_conversions_per_position": per_position,
              "host_giant_step_conversions": sum(application.conversions for application in verified)}
    if not complete:
        # A live capture may stop between a block's last sample and its aggregate.
        unaggregated = applications[len(verified):]
        report["block_application_in_progress"] = any(not application.finished for application in unaggregated)
        report["completed_block_awaiting_aggregate"] = any(application.finished for application in unaggregated)
    return {"projection_modulus_down": report}


def complete_lines(path):
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return []
    complete, separator, _ = data.rpartition(b"\n")
    return (complete + separator).decode().splitlines()


def verify_prefill_progress(lines, oracle, renewal, lazy_refresh_cache_mib, *,
                            stream_mapped_keys, pin_offsets, isolated, small_channel_ring, compact_residual_keys=False,
                            file_backed_refresh_cache=False, stream_generated_client_keys=False,
                            projection_moddown=None):
    full = runpy.run_path(str(RESULTS / "verify-full-radeon.py"))
    projection = next((i for i, line in enumerate(lines) if line.startswith("Encrypted vocabulary: ")), len(lines))
    lines = lines[:projection + 1]
    log = "\n".join(lines)
    requests = [i for i, line in enumerate(lines) if line.startswith("Seeded request:")]
    expansions = [i for i, line in enumerate(lines) if line.startswith("Seeded expansion:")]
    first_block = next((i for i, line in enumerate(lines) if line.startswith("Evaluated encrypted block ")), len(lines))
    wire_bytes, _ = renewal["request_wire_profile"](small_channel_ring, compact_residual_keys=compact_residual_keys)
    startup = renewal["verify_channel_ring"](log, small_channel_ring, ready=first_block < len(lines))
    startup.update(renewal["verify_compact_residual_mapping"](log, compact_residual_keys, ready=first_block < len(lines)))
    if small_channel_ring and first_block < len(lines) and "packed_channel_key_mapping_bytes" not in startup:
        raise ValueError("the evaluator did not map the smaller channel keys before block evaluation")
    if requests:
        expected = f"Seeded request: {wire_bytes} bytes"
        if len(requests) != 1 or lines[requests[0]] != expected or requests[0] >= first_block:
            raise ValueError("prefill has an unexpected encrypted request")
        startup.update(verify_isolation(log, isolated))
    if expansions:
        if len(expansions) != 1 or not requests or not requests[0] < expansions[0] < first_block:
            raise ValueError("prefill key expansion differs from the enrolled request")
        durations = next(full["records"](log, "Seeded expansion:",
                                        r"Seeded expansion: residual (\S+), refresh (\S+)(?: including receive)?"))
        for duration in durations:
            full["seconds"](duration)
        startup.update(verify_refresh_key_storage(log, lazy_refresh_cache_mib, complete=False,
                                                 stream_mapped_keys=stream_mapped_keys, pin_offsets=pin_offsets,
                                                 file_backed_refresh_cache=file_backed_refresh_cache))
    if first_block < len(lines) and not expansions:
        raise ValueError("prefill block work precedes encrypted key setup")
    startup.update(verify_seeded_client_writer(log, stream_generated_client_keys, ready=bool(expansions)))

    summarize = runpy.run_path(str(RESULTS / "summarize-radeon-autonomous.py"))
    positions = len(oracle["prompt_token_ids"])
    frame = next(full["evaluation_frames"](positions, REPLIES))
    prefill = summarize["prefill_times"](log, full["LAYERS"], positions, complete=False)
    done = prefill["completed_block_evaluations"]
    renewal["verify_schedule"](log, [frame[:done]], oracle["parallel_blocks"], full["SCAN_WINDOW"], False)
    return {"prefill": {**prefill, "scheduled_block_evaluations": len(frame),
                        "encrypted_request_verified": bool(requests),
                        "key_setup_verified": bool(expansions)}, **startup,
            **verify_projection_moddown(lines, projection_moddown, complete=False)}


def verify_progress(out, oracle, fits_sha256, lazy_refresh_cache_mib=None, *,
                    stream_mapped_keys=False, pin_offsets=None, isolated=False, small_channel_ring=False, compact_residual_keys=False,
                    file_backed_refresh_cache=False, stream_generated_client_keys=False, projection_moddown=None):
    autonomous = runpy.run_path(str(RESULTS / "verify-radeon-autonomous.py"))
    renewal = runpy.run_path(str(RESULTS / "verify-radeon-autonomous-renewal.py"))
    baseline = json.loads((RESULTS / "tuned-radeon-fused-moddown.json").read_text())
    selector = json.loads((RESULTS / "radeon-short-comparisons-device.json").read_text())
    expected = autonomous["verify_baseline"](oracle, baseline, fits_sha256, REPLIES)
    if oracle["parallel_blocks"] != baseline["parallel_blocks"]:
        raise ValueError("the oracle uses a different shared normalization schedule")
    planned_refreshes = renewal["selector_refreshes"](selector, TAIL)

    # The capture writes a token record before its arrival record. Read them
    # in reverse order so a capture that's still writing can be inspected.
    arrivals = [json.loads(line) for line in complete_lines(out / "reply-arrivals.jsonl")]
    replies = complete_lines(out / "client-replies.jsonl")
    count = len(arrivals)
    if count > REPLIES or len(replies) > REPLIES or len(replies) < count:
        raise ValueError("inconsistent streamed reply and arrival records")
    observed_state = {"trace_errors": []}
    autonomous["verify_replies"]("\n".join(replies), expected[:len(replies)], observed_state)
    if observed_state["trace_errors"]:
        raise ValueError(observed_state["trace_errors"][0])
    previous = 0.0
    for index, arrival in enumerate(arrivals, start=1):
        seconds = arrival["seconds_from_launch"]
        selections = arrival["completed_selections"]
        if (type(selections) is not int or selections != index or type(seconds) not in (int, float)
                or not math.isfinite(seconds) or seconds <= previous):
            raise ValueError("invalid or out-of-order streamed reply arrival")
        previous = seconds
    status = {
        "reply_format": "RCB1",
        "selector_tail": TAIL,
        "planned_replies": REPLIES,
        "verified_prefix_replies": count,
        "unpaired_client_records": len(replies) - count,
        "full_run_verified": False,
    }
    lines = complete_lines(out / "evaluator.log")
    if count == 0:
        return {**status, **verify_prefill_progress(
            lines, oracle, renewal, lazy_refresh_cache_mib, stream_mapped_keys=stream_mapped_keys,
            pin_offsets=pin_offsets, isolated=isolated, small_channel_ring=small_channel_ring,
            compact_residual_keys=compact_residual_keys,
            file_backed_refresh_cache=file_backed_refresh_cache, stream_generated_client_keys=stream_generated_client_keys,
            projection_moddown=projection_moddown)}

    selections = [index for index, line in enumerate(lines) if line.startswith("Encrypted selection: ")]
    if len(selections) < count:
        raise ValueError("a client reply has no completed selector in the evaluator trace")
    prefix = "\n".join(lines[:selections[count-1]+1])
    trace = autonomous["verify_trace"](prefix, len(oracle["prompt_token_ids"]), count,
                                       require_feedback=True, selector_refreshes=planned_refreshes,
                                       require_modulus_down_summary=False)
    errors = trace.pop("trace_errors")
    if errors:
        raise ValueError(errors[0])
    full = runpy.run_path(str(RESULTS / "verify-full-radeon.py"))
    frames = list(full["evaluation_frames"](len(oracle["prompt_token_ids"]), count))
    schedule = renewal["verify_schedule"](prefix, frames, oracle["parallel_blocks"], full["SCAN_WINDOW"], False)
    wire_bytes, _ = renewal["request_wire_profile"](small_channel_ring, compact_residual_keys=compact_residual_keys)
    if trace["encrypted_client_request_bytes"] != [wire_bytes]:
        raise ValueError("the encrypted request size differs from the enrolled wire profile")
    key_setup = renewal["verify_channel_ring"](prefix, small_channel_ring, ready=True)
    key_setup.update(renewal["verify_compact_residual_mapping"](prefix, compact_residual_keys, ready=True))
    if small_channel_ring and "packed_channel_key_mapping_bytes" not in key_setup:
        raise ValueError("the evaluator did not map the smaller channel keys before block evaluation")
    profiles = verify_selector_profiles(prefix, count)
    key_storage = verify_refresh_key_storage(prefix, lazy_refresh_cache_mib, complete=False,
                                             stream_mapped_keys=stream_mapped_keys, pin_offsets=pin_offsets,
                                             file_backed_refresh_cache=file_backed_refresh_cache)
    startup = verify_seeded_client_writer(prefix, stream_generated_client_keys, ready=True)
    projection = verify_projection_moddown(prefix.splitlines(), projection_moddown, complete=True)
    return {**status, **trace, **schedule, **key_setup, "arrival_seconds": [row["seconds_from_launch"] for row in arrivals],
            "selector_refresh_profiles": profiles, **key_storage, **startup, **verify_isolation(prefix, isolated),
            **projection}


def verify_capture(out, capture_report, oracle, fits_sha256, lazy_refresh_cache_mib=None, *,
                   stream_mapped_keys=False, pin_offsets=None, isolated=False, small_channel_ring=False, compact_residual_keys=False,
                   file_backed_refresh_cache=False, stream_generated_client_keys=False, projection_moddown=None):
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
    report = verify_run(oracle, fits_sha256, trace, replies, REPLIES, paired=False, selector_tail=TAIL,
                        small_channel_ring=small_channel_ring, compact_residual_keys=compact_residual_keys)
    if small_channel_ring and "packed_channel_key_mapping_bytes" not in report:
        raise ValueError("the evaluator did not map the smaller channel keys before block evaluation")
    profiles = verify_selector_profiles(trace, REPLIES)
    key_storage = verify_refresh_key_storage(trace, lazy_refresh_cache_mib, complete=True,
                                             stream_mapped_keys=stream_mapped_keys, pin_offsets=pin_offsets,
                                             file_backed_refresh_cache=file_backed_refresh_cache)
    startup = verify_seeded_client_writer(trace, stream_generated_client_keys, ready=True)
    projection = verify_projection_moddown(trace.splitlines(), projection_moddown, complete=True)
    return {**report, "reply_format": "RCB1", "delivery": "streamed", "wall_seconds_including_setup": wall,
            "time_to_first_reply_seconds": first, "time_between_replies_seconds": second - first,
            "selector_refresh_profiles": profiles,
            "sampled_memory": summarize_memory(capture_report["samples"]), **key_storage, **startup,
            **verify_isolation(trace, isolated), **projection}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("export", "oracle", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--binary", type=Path, help="start a profiled streamed generation run")
    mode.add_argument("--verify-progress", action="store_true", help="verify the completed reply prefix of an existing capture")
    parser.add_argument("--gpu", default="RX 5700 XT")
    parser.add_argument("--gpu-memory-counter", type=Path, help="optional AMDGPU mem_info_vram_used sysfs file")
    parser.add_argument("--release-verified-weights", action="store_true", help="drop clean model pages after checksum reads")
    parser.add_argument("--small-channel-ring", action="store_true",
                        help="request and verify the degree-32,768 packed channels")
    parser.add_argument("--compact-residual-keys", action="store_true",
                        help="request and verify the smaller compact residual key bundle")
    rotation_cache = parser.add_mutually_exclusive_group()
    rotation_cache.add_argument("--lazy-refresh-cache-mib", type=int,
                                help="map received refresh-key coefficients and cap retained generated rotations in MiB")
    rotation_cache.add_argument("--file-backed-refresh-cache", action="store_true",
                                help="expand each requested refresh rotation into a disk-backed mapping")
    parser.add_argument("--stream-mapped-keys", action="store_true", help="receive key coefficients into their mappings")
    parser.add_argument("--stream-generated-client-keys", action="store_true",
                        help="generate and send each seeded evaluation key in sequence on the client")
    parser.add_argument("--pin-refresh-rotations", help="retain only the specified comma-separated refresh rotations")
    parser.add_argument("--projection-moddown", choices=sorted(PROJECTION_MODDOWN_CONVERSIONS),
                        help="run and verify the compact projections with stock or shared giant-step modulus-down")
    parser.add_argument("--isolate-evaluator", type=Path, metavar="RENDER_NODE",
                        help="launch the evaluator in local namespaces with only this DRM render node")
    args = parser.parse_args()
    if args.compact_residual_keys and not args.small_channel_ring:
        parser.error("--compact-residual-keys requires --small-channel-ring")
    if args.lazy_refresh_cache_mib is not None and not 0 <= args.lazy_refresh_cache_mib < 2**32:
        parser.error("--lazy-refresh-cache-mib requires a nonnegative 32-bit MiB count")
    if args.pin_refresh_rotations is not None:
        if args.lazy_refresh_cache_mib is None or re.fullmatch(r"-?\d+(?:,-?\d+)*", args.pin_refresh_rotations, re.ASCII) is None:
            parser.error("--pin-refresh-rotations requires --lazy-refresh-cache-mib and comma-separated integer offsets")
    key_options = {"stream_mapped_keys": args.stream_mapped_keys, "pin_offsets": args.pin_refresh_rotations,
                   "file_backed_refresh_cache": args.file_backed_refresh_cache,
                   "stream_generated_client_keys": args.stream_generated_client_keys}
    isolated = args.isolate_evaluator is not None
    export, oracle, out = (path.resolve() for path in (args.export, args.oracle, args.out))
    try:
        if args.verify_progress:
            if not out.is_dir():
                raise ValueError("the capture directory does not exist")
            progress = verify_progress(out, json.loads(oracle.read_text()), digest(export / "fits.json"),
                                       args.lazy_refresh_cache_mib, **key_options, isolated=isolated,
                                       small_channel_ring=args.small_channel_ring,
                                       compact_residual_keys=args.compact_residual_keys, projection_moddown=args.projection_moddown)
            print(json.dumps(progress, indent=2, allow_nan=False))
            return
        binary = args.binary.resolve()
        out.mkdir(mode=0o700)
        command, plan, fits, fits_sha256 = prepare(
            binary, export, oracle, args.gpu, args.release_verified_weights, small_channel_ring=args.small_channel_ring,
            compact_residual_keys=args.compact_residual_keys)
        if args.gpu_memory_counter is not None:
            int(args.gpu_memory_counter.read_text())
        binary_sha256 = digest(binary)
        env = evaluator_environment(fits, out, args.lazy_refresh_cache_mib, **key_options,
                                    projection_moddown=args.projection_moddown)
        if isolated:
            command = stage_isolated_evaluator(command, fits, env, out, args.isolate_evaluator)
        capture_report = capture(command, plan["prompt_token_ids"], env, out, args.gpu_memory_counter, isolated=isolated)
        result = verify_capture(out, capture_report, plan, fits_sha256, args.lazy_refresh_cache_mib,
                                **key_options, isolated=isolated, small_channel_ring=args.small_channel_ring,
                                compact_residual_keys=args.compact_residual_keys, projection_moddown=args.projection_moddown)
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
