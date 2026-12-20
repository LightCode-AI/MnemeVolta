#!/usr/bin/env python3
"""Validate the allow-listed, sanitized public benchmark data (stdlib only)."""

from __future__ import annotations

import json
import ipaddress
import math
import re
import statistics
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "results.json"


class ValidationError(ValueError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def exact_keys(obj: dict, expected: set[str], label: str) -> None:
    require(isinstance(obj, dict), f"{label}: expected object")
    actual = set(obj)
    require(actual == expected, f"{label}: keys differ; missing={sorted(expected-actual)}, unexpected={sorted(actual-expected)}")


def finite_number(value: object, label: str) -> float:
    require(isinstance(value, (int, float)) and not isinstance(value, bool), f"{label}: expected number")
    require(math.isfinite(value), f"{label}: must be finite")
    return float(value)


def validate_private_content(data: dict) -> None:
    serialized = json.dumps(data, ensure_ascii=False)
    forbidden_patterns = {
        "absolute unix path": r"/(?:root|home|mnt|srv|opt|tmp)/",
        "windows drive path": r"\b[A-Za-z]:\\",
        "private IPv4": r"\b(?:10\.(?:\d{1,3}\.){2}\d{1,3}|192\.168\.(?:\d{1,3}\.)\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.(?:\d{1,3}\.)?\d{1,3})\b",
        "email address": r"\b[^\s@]+@[^\s@]+\.[^\s@]+\b",
        "prompt or response fields": r'"(?:prompt|prompt_text|prompt_sources|text|completion|output_text|generated_text|token_ids)"\s*:',
        "sha256 fingerprint": r"\b[0-9a-f]{64}\b",
    }
    for label, pattern in forbidden_patterns.items():
        require(re.search(pattern, serialized, re.IGNORECASE) is None, f"privacy scan: found {label}")
    for candidate in re.findall(r"(?<![\w.])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![\w.])", serialized):
        try:
            address = ipaddress.ip_address(candidate)
        except ValueError:
            continue
        require(not (address.is_private or address.is_loopback or address.is_link_local), "privacy scan: found local/private IP address")

    allowed = {
        "schema_version", "measurement_scope", "legacy_deployment", "runs", "http_check", "quality_evaluation",
        "paired_decode", "volta_boost", "volta_boost2", "volta_boost3", "text_tp2",
    }
    exact_keys(data, allowed, "root")
    require(data["schema_version"] == 2, "expected results schema 2")
    require(len(data["runs"]) == 5, "expected five public 64-GiB-profile runs")

    # Exact schemas below prevent unreviewed fields from carrying raw evidence.
    # Public prose may explain that service details are excluded; only structured
    # values matching sensitive-data patterns are rejected here.


def validate_scope(scope: dict) -> None:
    exact_keys(
        scope,
        {
            "host_memory_budget_gib", "tensor_parallel_workers", "slots", "capacity_per_slot_tokens",
            "slots_fully_allocated_before_timing", "slot_allocation_bytes_per_worker",
            "max_observed_device_memory_mib", "draft_model", "kv_encoding", "quantized_weight_format",
            "prompt_fill_repeated", "decode_steps_per_stream", "trials_per_case", "timing_units", "data_policy",
        },
        "measurement_scope",
    )
    require(scope["host_memory_budget_gib"] == 64, "expected 64 GiB memory-budget profile")
    require(scope["tensor_parallel_workers"] == 2 and scope["slots"] == 2, "expected two workers and two slots")
    require(scope["capacity_per_slot_tokens"] == 524288, "expected 512K configured capacity per slot")
    require(scope["slots_fully_allocated_before_timing"] is True, "both full-capacity slots must be allocated before timing")
    require(scope["slot_allocation_bytes_per_worker"] == 1813176320, "unexpected recorded per-slot allocation")
    require(scope["prompt_fill_repeated"] is False, "new-build prompt fills must not loop/repeat")
    require(scope["decode_steps_per_stream"] == 128 and scope["trials_per_case"] == 3, "expected three 128-step trials")


def validate_runs(runs: list[dict]) -> None:
    ids = {"base-8k", "host-8k", "optimized-8k", "base-32k", "optimized-32k"}
    require({run.get("id") for run in runs} == ids, "unexpected run IDs")
    common = {
        "id", "build_class", "work_tokens", "capacity_per_slot_tokens", "slots_fully_allocated_before_timing",
        "prompt_fill_repeated", "trials", "decode_steps_per_stream", "single_prefill_tok_s",
        "single_decode_tok_s", "dual_decode_aggregate_tok_s", "dual_decode_per_stream_tok_s",
        "load_and_reserve_seconds_observed", "ple_prefill_seconds_observed", "ple_bytes_resident_before",
        "ple_bytes_resident_after", "ple_refill_bytes", "legacy_speedup_factors",
        "first_token_chain_difference_from_legacy", "all_token_chains_equal_to_legacy",
    }
    for run in runs:
        exact_keys(run, common | ({"change_vs_64_gib_profile_baseline_percent"} if run["id"] in {"host-8k", "optimized-8k", "optimized-32k"} else set()), run["id"])
        require(run["capacity_per_slot_tokens"] == 524288 and run["slots_fully_allocated_before_timing"] is True, f"{run['id']}: 512K slots not fully allocated")
        require(run["prompt_fill_repeated"] is False and run["trials"] == 3 and run["decode_steps_per_stream"] == 128, f"{run['id']}: trial protocol mismatch")
        require(run["work_tokens"] in (8192, 32768), f"{run['id']}: unsupported work depth")
        for key in ("single_prefill_tok_s", "single_decode_tok_s", "dual_decode_aggregate_tok_s"):
            series = run[key]
            require(isinstance(series, list) and len(series) == 3, f"{run['id']}.{key}: expected three measurements")
            require(all(finite_number(item, f"{run['id']}.{key}") > 0 for item in series), f"{run['id']}.{key}: rates must be positive")
        dual = run["dual_decode_per_stream_tok_s"]
        require(len(dual) == 3 and all(len(pair) == 2 for pair in dual), f"{run['id']}: expected two per-stream rates for each trial")
        require(all(finite_number(rate, f"{run['id']}.dual_decode_per_stream_tok_s") > 0 for pair in dual for rate in pair), f"{run['id']}: invalid per-stream rate")
        require(run["all_token_chains_equal_to_legacy"] is False, f"{run['id']}: accuracy boundary must not be hidden")
        require(set(run["legacy_speedup_factors"]) == {"single_prefill", "single_decode", "dual_decode_aggregate"}, f"{run['id']}: speedup fields mismatch")
        require(all(finite_number(value, f"{run['id']}.legacy_speedup_factors") > 0 for value in run["legacy_speedup_factors"].values()), f"{run['id']}: invalid legacy speedup")
        if "change_vs_64_gib_profile_baseline_percent" in run:
            require(set(run["change_vs_64_gib_profile_baseline_percent"]) == {"single_prefill", "single_decode", "dual_decode_aggregate"}, f"{run['id']}: ablation fields mismatch")
        delta = run["first_token_chain_difference_from_legacy"]
        require(set(delta) == {"single", "dual_per_slot"} and len(delta["dual_per_slot"]) == 2, f"{run['id']}: chain comparison fields mismatch")

    by_id = {run["id"]: run for run in runs}
    require(by_id["optimized-8k"]["ple_refill_bytes"] == 0, "optimized 8K run must report warm table cache")
    require(by_id["base-8k"]["ple_refill_bytes"] > 0, "initial 8K run must record cold/missing PLE pages")
    require(by_id["base-32k"]["ple_refill_bytes"] == 0 and by_id["optimized-32k"]["ple_refill_bytes"] == 0, "32K trials must record resident PLE")
    require(by_id["base-32k"]["first_token_chain_difference_from_legacy"] == {"single": None, "dual_per_slot": [None, 80]}, "32K legacy-chain difference position changed")


def validate_legacy(data: dict) -> None:
    legacy = data["legacy_deployment"]
    require(set(legacy) == {"note", "short_work_depth", "full_capacity_stress"}, "legacy deployment fields mismatch")
    require(len(legacy["short_work_depth"]) == 2, "expected legacy 8K and 32K short-work-depth baselines")
    require("stress" in legacy["note"].lower() and "short-work-depth" in legacy["note"].lower(), "legacy data must distinguish stress from short-depth results")
    for item in legacy["short_work_depth"]:
        require(item["work_tokens"] in (8192, 32768), "unexpected legacy work depth")
        if item["work_tokens"] == 8192:
            expected = {"work_tokens", "trials", "single_prefill_tok_s_median", "single_decode_tok_s_median", "dual_decode_aggregate_tok_s_median"}
            require(set(item) == expected and item["trials"] == 3, "legacy 8K comparison should be marked three trials")
            rate_keys = ("single_prefill_tok_s_median", "single_decode_tok_s_median", "dual_decode_aggregate_tok_s_median")
        else:
            expected = {"work_tokens", "trials", "single_prefill_tok_s", "single_decode_tok_s", "dual_decode_aggregate_tok_s"}
            require(set(item) == expected and item["trials"] == 1, "legacy 32K comparison should be marked one trial with scalar rates")
            rate_keys = ("single_prefill_tok_s", "single_decode_tok_s", "dual_decode_aggregate_tok_s")
        for key in rate_keys:
            require(finite_number(item[key], f"legacy.{key}") > 0, f"legacy.{key}: invalid rate")
    stress = legacy["full_capacity_stress"]
    require(set(stress) == {
        "trials", "prompt_fill_repeated", "single_prefill_input_tokens", "single_prefill_tok_s",
        "single_decode_context_start_tokens", "single_decode_steps", "single_decode_tok_s",
        "dual_decode_context_start_tokens_per_slot", "dual_decode_steps_per_slot",
        "dual_decode_aggregate_tok_s", "context_reached_tokens_per_slot",
    }, "legacy stress-test fields mismatch")
    require(stress["prompt_fill_repeated"] is True, "legacy full-capacity test must be labeled repeated-fill stress")
    require(stress["context_reached_tokens_per_slot"] == 524288, "legacy stress context did not reach 512K")
    require(stress["trials"] == 1, "legacy full-capacity stress must not be mislabeled as a three-run benchmark")
    require(stress["single_prefill_input_tokens"] == 524032 and stress["single_decode_context_start_tokens"] == 524032, "legacy stress prefill/decode start depth mismatch")
    require(stress["single_decode_steps"] == 128 and stress["dual_decode_steps_per_slot"] == 128, "legacy stress decode step count mismatch")
    for key in ("single_prefill_tok_s", "single_decode_tok_s", "dual_decode_aggregate_tok_s"):
        require(finite_number(stress[key], f"legacy stress.{key}") > 0, f"legacy stress.{key}: invalid rate")


def validate_http(data: dict) -> None:
    http = data["http_check"]
    require(set(http) == {
        "work_tokens_per_request", "requests", "capacity_per_slot_tokens",
        "output_tokens_including_prefill_first_token_per_request", "returned_token_matches_to_optimized_build",
        "request_seconds", "readiness_seconds_observed", "reference_scope",
    }, "HTTP evidence fields mismatch")
    require(http["requests"] == 2 and http["work_tokens_per_request"] == 8192, "HTTP sample scope mismatch")
    require(http["capacity_per_slot_tokens"] == 524288, "HTTP check must use the 512K configured capacity")
    require(http["output_tokens_including_prefill_first_token_per_request"] == 129, "HTTP token count mismatch")
    require(http["returned_token_matches_to_optimized_build"] == [129, 129], "HTTP optimized-build chain match mismatch")
    require(len(http["request_seconds"]) == 2 and all(finite_number(x, "HTTP request time") > 0 for x in http["request_seconds"]), "HTTP timing mismatch")


def validate_paired(data: dict) -> None:
    """Recompute throughput from elapsed time, not from rounded table entries."""
    run = data["paired_decode"]
    fixed = {
        "profile": "paired-tp2-v2", "build": "isolated_incremental_sm70",
        "capacity_per_slot_tokens": 524288, "slot_bytes_per_rank": [[1813176320] * 2] * 2,
        "q8_plane_bytes_per_rank": 581427200, "prefill_chunk_tokens": 512,
        "decode_steps_per_stream": 128, "prefix_reuse": False, "draft_model": False,
        "full_depth_tested": False, "quality_evaluated": False,
        "sample_interval_ms": 150, "reference": "fixed_greedy_chains",
    }
    exact_keys(run, set(fixed) | {
        "peak_used_mib", "minimum_free_mib", "matched_chains", "matched_predictions",
        "decode_gain_vs_interleaved_8k_percent", "cases", "http_check",
    }, "paired_decode")
    for key, value in fixed.items():
        require(type(run[key]) is type(value) and run[key] == value, f"paired_decode: unexpected {key}")
    for key in ("peak_used_mib", "minimum_free_mib"):
        require(isinstance(run[key], list) and len(run[key]) == 2 and
                all(type(v) is int and 0 < v <= 16384 for v in run[key]), f"invalid {key}")
    expected = {(8192, "single"), (8192, "interleaved"), (8192, "paired"),
                (32768, "single"), (32768, "paired")}
    rates = {}
    chains = 0
    for case in run["cases"]:
        exact_keys(case, {"input_per_stream", "schedule", "prefill_ns", "decode_ns",
                          "median_prefill_tok_s", "median_decode_tok_s"}, "paired_decode case")
        depth, schedule = case["input_per_stream"], case["schedule"]
        key = (depth, schedule)
        require(key in expected and key not in rates, "unexpected or duplicate paired_decode case")
        streams = 1 if schedule == "single" else 2
        chains += 3 * streams
        for phase, count in (("prefill", depth), ("decode", run["decode_steps_per_stream"])):
            elapsed = case[phase + "_ns"]
            require(isinstance(elapsed, list) and len(elapsed) == 3 and
                    all(type(ns) is int and 0 < ns < 10**12 for ns in elapsed), f"{key}: invalid {phase} times")
            measured = statistics.median(streams * count * 1e9 / ns for ns in elapsed)
            recorded = finite_number(case[f"median_{phase}_tok_s"], phase)
            require(round(measured, 2) == recorded, f"{key}: stale {phase} median")
            if phase == "decode":
                rates[key] = measured
    require(set(rates) == expected, "missing paired_decode case")
    gain = (rates[8192, "paired"] / rates[8192, "interleaved"] - 1) * 100
    require(round(gain, 2) == run["decode_gain_vs_interleaved_8k_percent"], "stale paired gain")
    require(run["matched_chains"] == chains and run["matched_predictions"] == chains * 129,
            "expected a prefill prediction and 128 decode steps per chain")
    http = run["http_check"]
    exact_keys(http, {"host_cache_gib", "matched_output_lengths", "cancel_and_reuse",
                      "paired_request_steps", "paired_warmup_steps", "second_row_exchanges_per_rank"},
               "paired_decode HTTP")
    require(http["host_cache_gib"] == 16 and http["cancel_and_reuse"] is True and
            http["matched_output_lengths"] == [[129, 129], [33, 129], [129, 17]], "paired HTTP coverage")
    require(http["paired_warmup_steps"] == 1 and type(http["paired_request_steps"]) is int and
            http["paired_request_steps"] > 0 and
            http["second_row_exchanges_per_rank"] == 80 * (1 + http["paired_request_steps"]),
            "paired HTTP exchange count mismatch")


def validate_volta_boost(data: dict, section: str) -> None:
    run = data[section]
    fixed = {
        "same_machine": True, "candidate_build": "isolated_sm70_graph_incremental_link",
        "long_build": "final", "slots": 2, "capacity_per_slot_tokens": 524288,
        "slots_fully_allocated_before_timing": True, "vision_encoder_loaded": "F16",
        "timing_scope": "text_only_engine", "throughput_scope": "aggregate_active_streams",
        "dual_prefill": "interleaved", "prefill_chunk_tokens": 512, "decode_steps_per_stream": 128,
        "prefix_reuse": False, "draft_model": False, "full_depth_tested": False,
        "reference": "fixed_greedy_chains",
    }
    names = ('baseline', 'final', 'long')
    if section in ('volta_boost2', 'volta_boost3'):
        fixed.update(baseline_revision='ed04114', kv_encoding='seal4', tensor_parallel_workers=2,
                     weight_format='UD-Q4_K_M', decode_sync='each_step')
    if section == 'volta_boost3':
        names += ('public_driver',)
        steps, trials, layers = fixed['decode_steps_per_stream'], 3, 80
        # Both singleton warmups, one pair, three free-running reference checks,
        # then one singleton and one paired trajectory per timed trial.
        fixed.update(headline_run='public_driver', profile='paired-tp2-boost3',
                     slot_bytes_per_rank=1813176320, q8_plane_bytes_per_rank=581427200,
                     vision_arena_bytes=32709632, public_full_logit_steps_per_stream=steps,
                     public_exchange_epochs_per_rank=layers * (3 + (3 + 2 * trials) * steps),
                     public_paired_epochs_per_rank=layers * (1 + trials * steps),
                     sample_interval_ms=150, minimum_free_mib=[92, 134])
    exact_keys(run, set(fixed) | {"matched_chains", "matched_predictions", "cases"}, section)
    for key, value in fixed.items():
        require(type(run[key]) is type(value) and run[key] == value, f"{section}: unexpected {key}")

    expected = {(name, schedule) for name in names for schedule in ("single", "paired")}
    chains = 0
    for case in run["cases"]:
        exact_keys(case, {"run", "input_per_stream", "schedule", "trials", "matched_chains",
                          "prefill_s", "decode_s", "median_prefill_tok_s", "median_decode_tok_s"}, "volta_boost case")
        key = (case["run"], case["schedule"])
        require(key in expected, "unexpected or duplicate volta_boost case")
        expected.remove(key)
        depth, trials = (32768, 1) if case["run"] == "long" else (8192, 3)
        streams = 1 if case["schedule"] == "single" else 2
        require(case["input_per_stream"] == depth and type(case["trials"]) is int and case["trials"] == trials,
                f"{key}: unexpected depth or trial count")
        require(type(case["matched_chains"]) is int and case["matched_chains"] == trials * streams,
                f"{key}: chain count mismatch")
        chains += trials * streams
        for phase, count in (("prefill", depth), ("decode", run["decode_steps_per_stream"])):
            elapsed = case[phase + "_s"]
            require(isinstance(elapsed, list) and len(elapsed) == trials and
                    all(0 < finite_number(s, phase) < 1000 for s in elapsed), f"{key}: invalid {phase} times")
            measured = statistics.median(streams * count / s for s in elapsed)
            require(round(measured, 2) == finite_number(case[f"median_{phase}_tok_s"], phase),
                    f"{key}: stale {phase} median")
    require(not expected, "missing volta_boost case")
    require(run["matched_chains"] == chains and run["matched_predictions"] == chains * (1 + run["decode_steps_per_stream"]),
            "volta_boost: expected one prefill prediction and 128 decode steps per chain")


def validate_text_tp2(run: dict) -> None:
    """Only numeric trial evidence, never prompts, predictions, fingerprints or logs."""
    def vector(values, n, label):
        require(isinstance(values, list) and len(values) == n, label)
        require(all(0 < finite_number(v, label) < 2000 for v in values), label)

    def rate(times, tokens, expected, label):
        require(round(statistics.median(tokens / x for x in times), 2) == finite_number(expected, label),
                label + " stale median")

    exact_keys(run, {"dual512", "decode8", "prefill8", "dynamic"}, "text_tp2")
    dual = run["dual512"]
    exact_keys(dual, {"inputs_per_slot", "baseline_s", "sharded_s", "baseline_tok_s", "sharded_tok_s",
                      "shards_per_rank", "witnessed_tiles_per_rank", "checked_blocks", "peak_mib",
                      "prefix_tokens", "mailbox_bytes", "q8_bytes", "baseline_segments_s",
                      "sharded_segments_s", "excluded_progress_per_slot"}, "dual512")
    require(dual["excluded_progress_per_slot"] == [491520], "excluded partial trial")
    require(dual["inputs_per_slot"] == 524288 and dual["prefix_tokens"] == 65536 and
            dual["mailbox_bytes"] == 13242368 and dual["q8_bytes"] == 581427200, "dual512 layout")
    require(dual["shards_per_rank"] == 2 * 10 * 3 * (524288 - 65536) // 512 and
            dual["witnessed_tiles_per_rank"] == 26880 and dual["checked_blocks"] == 2048,
            "dual512 coverage")
    require(type(dual["peak_mib"]) is int and 15000 <= dual["peak_mib"] <= 16384, "peak memory")
    for key in ("baseline", "sharded"):
        n = 1 if key == "baseline" else 3
        vector(dual[key + "_s"], n, key)
        rate(dual[key + "_s"], 1048576, dual[key + "_tok_s"], key)
        segments = dual[key + "_segments_s"]
        require(isinstance(segments, list) and len(segments) == n, key + " missing trials")
        for parts, total in zip(segments, dual[key + "_s"]):
            vector(parts, 4, key + " 128K intervals")
            require(math.isclose(sum(parts), total, abs_tol=1e-6), key + " inconsistent split times")
    dec = run["decode8"]
    profiles = {"unsloth_512": 5, "unsloth_8192": 5, "atomic_512": 5, "atomic_8192": 3}
    exact_keys(dec, set(profiles), "eight-way cases")
    for key, n in profiles.items():
        case = dec[key]
        exact_keys(case, {"base_s", "optimized_s", "base_tok_s", "optimized_tok_s",
                          "p95_ms", "steps_each", "checked_per_round"}, key)
        require(case["steps_each"] == 128 and case["checked_per_round"] == 8 * 128, key)
        for tag in ("base", "optimized"):
            vector(case[tag + "_s"], n, tag)
            rate(case[tag + "_s"], 1024, case[tag + "_tok_s"], key)
        vector(case["p95_ms"], n, key)
    pp = run["prefill8"]
    exact_keys(pp, {"short", "continuous", "split", "long"}, "prefill8")
    for key, depth in {"short": 8192, "continuous": 32768, "split": 32768, "long": 131072}.items():
        item = pp[key]
        exact_keys(item, {"input_per_slot", "seconds", "tok_s"}, key)
        require(item["input_per_slot"] == depth, key)
        vector(item["seconds"], 1 if key == "long" else 3, key)
        rate(item["seconds"], 8 * depth, item["tok_s"], key)
    exact_keys(run["dynamic"], {"unsloth", "atomic"}, "dynamic")
    for item in run["dynamic"].values():
        exact_keys(item, {"anchors", "decode_positions", "logit_positions", "active_vocab"}, "dynamic")
        require(item == {"anchors": 16, "decode_positions": 869, "logit_positions": 144,
                         "active_vocab": 248077}, "dynamic test coverage")


def main() -> int:
    try:
        data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
        validate_private_content(data)
        validate_scope(data["measurement_scope"])
        validate_legacy(data)
        validate_runs(data["runs"])
        validate_http(data)
        validate_paired(data)
        validate_text_tp2(data["text_tp2"])
        for section in ('volta_boost', 'volta_boost2', 'volta_boost3'):
            validate_volta_boost(data, section)
        quality = data["quality_evaluation"]
        require(set(quality) == {"new_64_gib_profile_build_evaluated", "note"}, "quality-evaluation fields mismatch")
        require(quality["new_64_gib_profile_build_evaluated"] is False, "do not imply a new-build quality evaluation")
        by_id = {run["id"]: run for run in data["runs"]}
        legacy_by_depth = {item["work_tokens"]: item for item in data["legacy_deployment"]["short_work_depth"]}
        fields = {
            "single_prefill": "single_prefill_tok_s",
            "single_decode": "single_decode_tok_s",
            "dual_decode_aggregate": "dual_decode_aggregate_tok_s",
        }
        for run in data["runs"]:
            legacy = legacy_by_depth[run["work_tokens"]]
            for metric, series_key in fields.items():
                legacy_key = f"{metric}_tok_s_median" if run["work_tokens"] == 8192 else f"{metric}_tok_s"
                measured = statistics.median(run[series_key])
                recorded = run["legacy_speedup_factors"][metric]
                expected = measured / legacy[legacy_key]
                # Legacy public baselines are rounded; permit their rounding error.
                require(abs(recorded - expected) <= 0.03, f"{run['id']}: stale {metric} versus rounded legacy ratio")
            if "change_vs_64_gib_profile_baseline_percent" in run:
                base_id = "base-8k" if run["work_tokens"] == 8192 else "base-32k"
                base = by_id[base_id]
                for metric, series_key in fields.items():
                    expected = (statistics.median(run[series_key]) / statistics.median(base[series_key]) - 1) * 100
                    recorded = run["change_vs_64_gib_profile_baseline_percent"][metric]
                    require(abs(recorded - expected) <= 0.002, f"{run['id']}: stale {metric} baseline change")
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValidationError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print("PASS: historical and current timings, throughput, chain counts and HTTP evidence validated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
