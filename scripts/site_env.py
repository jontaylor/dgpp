"""Shared site settings. Parse .env as data; exported settings take precedence."""
import argparse
import getpass
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import shlex
import sys

ROOT = Path(__file__).resolve().parents[1]
# Non-secret execution switches retained by the measured streaming deployments.
DEPLOYMENT_ENV_KEYS = (
    "DGPP_MX_ROUTE_TILES", "DGPP_B12X_SIX_ROW_BLOCKS",
    "DGPP_EXL3_SINGLE_SLOT", "DGPP_EXL3_COMPACT_COLD", "DGPP_EXL3_INDEXED_ROTATION", "DGPP_EXL3_DIRECT_PREFILL", "DGPP_EXL3_PAGED_DECODE",
    "DGPP_EXL3_BATCH_DRAFT_GRAPH", "DGPP_EXL3_DECODE_FREQUENCY", "DGPP_EXL3_SHARE_SCALAR_DRAFT_GRAPHS",
    "DGPP_EXL3_FAST_HIT_ACCOUNTING", "DGPP_EXL3_RESIDENCY_TRACE", "DGPP_EXL3_RETAIN_DECODE_MISSES",
    "DGPP_EXL3_GLOBAL_LRU",
    "DGPP_EXL3_COALESCE_PROJECTIONS", "DGPP_EXL3_PARALLEL_PROJECTIONS", "DGPP_EXL3_DECODE_NOTIFY_COUNT", "DGPP_EXL3_FILL_PROJECTION_READERS", "DGPP_EXL3_HOST_PREFILL_SEGMENTS",
    "DGPP_EXL3_QKV_PAIR", "DGPP_EXL3_RESIDENT_ORDER", "DGPP_EXL3_NATIVE_DECODE_AIO",
    "DGPP_EXL3_SKIP_PREFILL_ROUTE_OUTPUT", "DGPP_EXL3_PREFILL_REUSE_VIEWS",
    "DGPP_EXL3_COMPACT_PREFILL_TILES", "DGPP_EXL3_FUSED_PREFILL_ACTIVATION", "DGPP_EXL3_PREFILL_WOA_ROW_TILES",
    "DGPP_EXL3_COMPACT_PREFILL_ACTIVATION",
    "DGPP_EXL3_PREFILL_TRIM_ROW_TILES", "DGPP_EXL3_PREFILL_TILE_STATS",
    "DGPP_EXL3_BATCH_MOE_TWO_BLOCKS", "DGPP_EXL3_DECODE_TRIM_ROW_TILES",
    "DGPP_EXL3_FUSED_DOWN_ROTATION", "DGPP_TRACE_ADMISSION_EVENTS", "DGPP_ADMISSION_GATHER_READY_AWARE", "DGPP_ADMISSION_NOTIFY_IDLE",
    "DGPP_DSPARK_ASYNC_DOWN", "DGPP_PREFIX_HEAP_TRIM",
    "DGPP_SHARED_GATE_PAIR", "DGPP_SHARED_WIDE_ROWS",
    "DGPP_DSV41_VERIFY_HEAD",
    "DGPP_DSV41_BATCH_DRAFT_EARLY_STOP",
    "DGPP_DSV41_MAPPED_CONFIDENCE",
    "DGPP_DSV41_PAGED_GRAPH_LIMIT", "DGPP_DSV41_PAGED_BATCH_VERIFY", "DGPP_EXL3_OVERLAP_TARGET_DESTROY",
    "DGPP_JOURNAL_BUSY_US", "DGPP_SCHED_RECHECK_DECODE_BURST",
    "DGPP_SCHED_PREFILL_FIRST_BUSY_BUDGET", "DGPP_PREFILL_GROUP_BUDGET_TRACE",
    "DGPP_CSA2_SOURCE_PAIR", "DGPP_CSA2_SOURCE_REUSE", "DGPP_CSA2_LISTED_MMA", "DGPP_CSA2_SOURCE_MMA",
    "DGPP_CSA2_CLUSTER_SELECT", "DGPP_CSA2_PLAIN_MMA", "DGPP_CSA2_PLAIN_WIDE_MMA",
    "DGPP_DSV41_FFN_PREFETCH_SKIP_DOWN", "DGPP_CSA2_VERIFY_PAIR", "DGPP_DSPARK_PAD_PARTIALS",
    "DGPP_MOE_B12X", "DGPP_MOE_FP4_GROUPED_DECODE",
    "DGPP_EAGER_PICK_TRANSPORT", "DGPP_DSV41_PAGED_DRAFT_GRAPH", "DGPP_EXPERT_ADJACENT_READS", "DGPP_EXPERT_WARP_PACKET",
    "DGPP_DSV41_SPARSE_GRAMMAR", "DGPP_DSV41_CONFIRMED_COPY", "DGPP_DSV41_DRAFT_CANDIDATES", "DGPP_DSV41_EARLY_DRAFT_INPUT", "DGPP_DSV41_FUSED_ROLLBACK", "DGPP_DSV41_ASYNC_DRAFT_APPEND", "DGPP_DSV41_DRAFT_OUTPUTS", "DGPP_DSV41_PAGED_GRAPH_TAIL", "DGPP_DSV41_PAGED_ASYNC_PROLOGUE",
    "DGPP_DSV41_PAGED_PDL", "DGPP_EXPERT_PREFILL_ADJACENT_READS", "DGPP_EXPERT_DEMAND_SIGNAL", "DGPP_EXPERT_EARLY_HIT_ACCOUNT", "DGPP_MHC_FIXED_DECODE", "DGPP_DSV41_PREFILL_MHC_VECTOR_UPDATE", "DGPP_CSA2_WIDE_VERIFY", "DGPP_DSV41_SPLIT_MHC",
    "DGPP_EXPERT_GPU_RESIDENT_WAVE", "DGPP_EXPERT_SMALL_HOST_PACKET", "DGPP_DSV41_PAIR_INDEX_QUERY", "DGPP_CSA2_EARLY_DECODE_WINDOW", "DGPP_EXPERT_SKIP_MASKED_TILES", "DGPP_EXPERT_STREAM_RELEASE", "DGPP_EXPERT_SHARED_BLOCKS", "DGPP_EXPERT_ROUTER_ROWS", "DGPP_EXPERT_ROUTE_BEFORE_SHARED",
    "DGPP_DSV41_FFN_LOOKAHEAD", "DGPP_DSV41_ATTENTION_LOOKAHEAD", "DGPP_DSV41_SHARED_PREFETCH_PROJECTIONS",
    "DGPP_DSV41_ROUTER_PREFETCH_KIB",
    "DGPP_DSV41_PICK_PREFETCH_MIB", "DGPP_MX_WOA_STREAM_WEIGHTS", "DGPP_MMA_COMPACT_ACTIVATIONS",
    "DGPP_DSV41_BATCH_DRAFT_DEPTH", "DGPP_DSV41_BATCH_DRAFT_CONFIDENCE", "DGPP_DSV41_COMPACT_BATCH_DRAFT_HEAD",
    "DGPP_DSV41_BATCH_DRAFT_MIN_DEPTH", "DGPP_EAGER_DRAFT_CONFIDENCE_TRACE",
    "DGPP_DSV41_ADAPT_NEURAL_DEPTH", "DGPP_DSPARK_MX_EXPERT_MMA",
    "DGPP_DSV41_MARKOV_CACHE", "DGPP_DSV41_MARKOV_LAYOUT", "DGPP_DSV41_MARKOV_BATCH", "DGPP_DSV41_MARKOV_SKIP_INACTIVE",
    "DGPP_DSV41_MARKOV_CONFIDENCE_FIRST",
    "DGPP_DSV41_MX_DRAFT_HEAD", "DGPP_DSV41_MX_WOB_DECODE", "DGPP_MMA_WARP_SCALES", "DGPP_MMA_WEIGHT_LOOKAHEAD",
    "DGPP_DSV41_LOOKUP_PROPOSALS", "DGPP_DSV41_GRAMMAR_PROPOSALS", "DGPP_DSV41_LOOKUP_ALTERNATE",
    "DGPP_EXPERT_GPU_SCATTER", "DGPP_EXPERT_VERIFY_RECORDS",
    "DGPP_MOE_ASYNC_MISSES", "DGPP_EXPERT_DEMAND_LOOKAHEAD",
    "DGPP_EXPERT_DIRECT_NATIVE_ADMISSION", "DGPP_EXPERT_EARLY_DEMAND",
    "DGPP_EXPERT_READY_WORKER", "DGPP_ENGRAM_DIRECT", "DGPP_ENGRAM_RESIDENT_SCALES", "DGPP_ENGRAM_PACKED_DIR",
    "DGPP_ENGRAM_ROW_CACHE_LOG2", "DGPP_ENGRAM_PRESTAGE_FIRST_READY",
    "DGPP_ENGRAM_PARALLEL_SMALL", "DGPP_ENGRAM_PERSISTENT_PREFILL", "DGPP_ENGRAM_READ_TRACE", "DGPP_EXPERT_GPU_PAGING",
    "DGPP_ENGRAM_PREFILL_AIO", "DGPP_ENGRAM_ROW_CACHE_CLOCK",
    "DGPP_EXPERT_GROUP_READS", "DGPP_MOE_RESIDENT_FIRST",
    "DGPP_EXPERT_CHUNK_DIRECT", "DGPP_EXPERT_BATCH_SCATTER",
    "DGPP_EXPERT_SHARED_PREFILL_EARLY", "DGPP_CSA2_PREFILL_SPLITS", "DGPP_CSA2_WIDE_DECODE_SPLITS", "DGPP_CSA2_TRIM_EMPTY_SPLITS",
    "DGPP_CSA2_BOUNDED_DECODE_ADDRESSES", "DGPP_CSA2_SHARE_LISTED_TILE", "DGPP_CSA2_GROUP_SPLIT_CTAS",
    "DGPP_CSA2_GROUP_SPLIT_CTAS_MIN_ROWS",
    "DGPP_CSA2_OMIT_EMPTY_ATTENTION_VALUES",
    "DGPP_DSV41_GPU_CANDIDATES", "DGPP_CSA2_PREFILL_MERGE4", "DGPP_CSA2_LISTED_PREFILL",
    "DGPP_EXPERT_POOL_VMM", "DGPP_MX_PACKED_SCALES", "DGPP_MX_PACKET", "DGPP_MX_PACKET_SIZE_CLASSES", "DGPP_MX_PACKET_DIRECT",
    "DGPP_MX_PACKET_DIRECT_PREFILL_GROUP", "DGPP_MX_PACKET_FLAT_PREBOUND", "DGPP_MX_GROUPED_WIDE_VERIFY",
    "DGPP_MX_PACKET_EAGER_DECODE_GROUP", "DGPP_MX_PACKET_SERVICE_DECODE_GROUP",
    "DGPP_MX_VERIFY_SINGLETONS", "DGPP_MX_NATIVE_VERIFY", "DGPP_MX_FUSED_ACTIVATION", "DGPP_AUDIT_PREFIX_REUSE",
    "DGPP_MOE_MX_NATIVE_PREFILL", "DGPP_MOE_MX_NATIVE_TILE_ROWS",
    "DGPP_MOE_MX_NATIVE_STAGES", "DGPP_MOE_MX_NATIVE_TAIL_SKIP",
    "DGPP_DSV41_BATCH_SOFT_SECOND",
    "DGPP_DSV41_MX_WOA_DECODE", "DGPP_DSV41_NATIVE_FP8_PREFILL", "DGPP_BULK_STREAM_ORDERED",
    "CUDA_MODULE_LOADING", "CUDA_DEVICE_MAX_CONNECTIONS", "DGPP_MEMORY_HEADROOM_MIB",
    "DGPP_EXL3_PREFILL_SHORT_TILES",
)

SITE_KEYS = (
    "DGPP_NODES", "DGPP_SSH_USER", "DGPP_CLUSTER_CONFIG",
    "DGPP_HTTP_PORT", "DGPP_FABRIC_PORT", "DGPP_JOURNAL_PORT",
    "DGPP_LOG_DIR", "DGPP_STAGE_DIR", "DGPP_RELEASE_DIR",
    "DGPP_HTTP_BIND", "DGPP_ROCE_DEVICES", "DGPP_ROCE_GID_INDICES",
    "HF_HOME", "HF_HUB_CACHE", "DGPP_RESIDENT_CACHE_DIR", "DGPP_RESIDENT_CACHE_VERIFY", "DGPP_NODE_OVERRIDES",
    "DGPP_BUILD_DIR", "DGPP_DATA_DIR",
    "DGPP_LOG_LEVEL", "DGPP_MLOCK", "DGPP_NO_SWAP",
    # The engine's L2 weight-prefetch knobs (src/kernels/l2_prefetch.hpp); site
    # settings so an A/B runs with the same setting on every rank.
    # The bus timeline (DGPP_BUS_TIMELINE=1: the graph windows' and the prefill
    # folds' decomposition at INFO) and the dense-lowering A/B switches
    # (DGPP_DSV41_DENSE_GEMV=1 for DeepSeek; DGPP_DENSE_GEMV_ROWS=n for the
    # session-core families, kernels/gemm.hpp): every rank the same, or the
    # ranks' walks differ.
    "DGPP_BUS_TIMELINE", "DGPP_BUS_TIMELINE_DUMP", "DGPP_DSV41_DENSE_GEMV", "DGPP_DENSE_GEMV_ROWS", "DGPP_DSV41_EAGER_FOLD",
)
NODE_KEYS = ("DGPP_ROCE_DEVICES", "DGPP_ROCE_GID_INDICES", "HF_HUB_CACHE", "DGPP_RESIDENT_CACHE_DIR",
    "DGPP_RESIDENT_CACHE_VERIFY",
    "DGPP_LOG_LEVEL", "DGPP_MLOCK", "DGPP_NO_SWAP",
    # The engine's L2 weight-prefetch knobs (src/kernels/l2_prefetch.hpp): an A/B runs
    # with the same setting on every rank.
    "DGPP_BUS_TIMELINE", "DGPP_BUS_TIMELINE_DUMP", "DGPP_DSV41_DENSE_GEMV", "DGPP_DENSE_GEMV_ROWS", "DGPP_DSV41_EAGER_FOLD",
)
SITE_KEYS += DEPLOYMENT_ENV_KEYS
NODE_KEYS += DEPLOYMENT_ENV_KEYS
DEFAULTS = {
    "DGPP_HTTP_PORT": "18080", "DGPP_FABRIC_PORT": "29970",
    "DGPP_JOURNAL_PORT": "29971", "DGPP_LOG_DIR": "~/dgpp/log",
    "DGPP_STAGE_DIR": "/tmp/bus4", "DGPP_RELEASE_DIR": "~/dgpp/releases",
    "DGPP_HTTP_BIND": "0.0.0.0",
}


def config_argument(value):
    """Do not let an unset shell variable select a different deployment."""
    if not value.strip():
        raise argparse.ArgumentTypeError("--config must not be empty; set CONFIG in this shell or pass the deployment filename")
    return value


def read_env(path):
    """Read allowlisted KEY=value assignments, optionally quoted.

    Values are single-line literals, with no interpolation or shell execution.
    Unrelated entries, including credentials, are not returned.
    """
    values = {}
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, separator, value = line.partition("=")
        key = key.strip()
        if key not in SITE_KEYS:
            continue
        if not separator:
            raise ValueError(f"{path}:{number}: expected {key}=value")
        value = value.strip()
        if value.startswith(("'", '"')):
            end = value.find(value[0], 1)
            if end < 0 or (value[end + 1:].strip() and not value[end + 1:].lstrip().startswith("#")):
                raise ValueError(f"{path}:{number}: invalid quoted value for {key}")
            value = value[1:end]
        else:
            value = re.split(r"\s+#", value, maxsplit=1)[0].rstrip()
        if "\0" in value:
            raise ValueError(f"{path}:{number}: invalid value for {key}")
        if key in values:
            raise ValueError(f"{path}:{number}: duplicate {key}")
        values[key] = value
    return values


def settings(environ=None):
    environ = os.environ if environ is None else environ
    path = Path(environ.get("DGPP_ENV_FILE", str(ROOT / ".env"))).expanduser()
    if path.exists():
        values = read_env(path)
    elif "DGPP_ENV_FILE" in environ:
        raise ValueError(f"site environment file does not exist: {path}")
    else:
        values = {}
    result = dict(DEFAULTS)
    result.update(values)
    result.update({key: environ[key] for key in SITE_KEYS if key in environ})
    for key in ("DGPP_BUILD_DIR", "DGPP_DATA_DIR"):
        if result.get(key):
            path = Path(result[key]).expanduser()
            result[key] = str(path if path.is_absolute() else ROOT / path)
    return result


def config_path(values=None):
    values = settings() if values is None else values
    path = Path(values.get("DGPP_CLUSTER_CONFIG") or "deploy/cluster_glm-5.3-flash_nvfp4-fp8_w4.json").expanduser()
    return str((path if path.is_absolute() else ROOT / path).resolve())


def site_nodes(values):
    nodes = values.get("DGPP_NODES", "").split()
    if not nodes:
        raise ValueError("set DGPP_NODES in .env to the node addresses in rank order")
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]*", node) for node in nodes):
        raise ValueError("DGPP_NODES must contain space-separated IP addresses or hostnames")
    if len(set(nodes)) != len(nodes):
        raise ValueError("DGPP_NODES must not contain duplicate nodes")
    return nodes


def ssh_user(values):
    user = values.get("DGPP_SSH_USER") or getpass.getuser()
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\$?", user):
        raise ValueError("DGPP_SSH_USER is not a valid SSH login name")
    return user


def port(values, name):
    value = values[f"DGPP_{name.upper()}_PORT"]
    if not value.isdigit() or not 1 <= int(value) <= 65535:
        raise ValueError(f"DGPP_{name.upper()}_PORT must be an integer in [1, 65535]")
    return int(value)


def site_paths(values):
    result = {name: values[f"DGPP_{name.upper()}"] for name in ("log_dir", "stage_dir", "release_dir")}
    for name in ("stage_dir", "release_dir"):
        value = result[name]
        if (not re.fullmatch(r"(?:/|~/)[A-Za-z0-9_./+@=-]+", value)
                or ".." in value.split("/") or not value.strip("~/.")):
            raise ValueError(f"DGPP_{name.upper()} must be an absolute or ~/ directory without spaces or shell syntax")
    if not result["log_dir"]:
        raise ValueError("DGPP_LOG_DIR must not be empty")
    return result


def deployment(path):
    cfg = json.loads(Path(path).read_text())
    if not isinstance(cfg, dict):
        raise ValueError("deployment config must be an object")
    if set(cfg) & {"nodes", "ssh_user"}:
        raise ValueError("move nodes and ssh_user out of the deployment JSON into .env; use world_size")
    unknown = set(cfg) - {"model", "world_size", "release", "engine", "paths", "http", "ports", "tokenizer", "nvme_cache", "environment"}
    if unknown:
        raise ValueError("unknown deployment keys: " + ", ".join(sorted(unknown)))
    execution_env = cfg.get("environment", {})
    if not isinstance(execution_env, dict) or set(execution_env) - set(DEPLOYMENT_ENV_KEYS):
        raise ValueError("environment may only contain supported deployment execution switches")
    for key, value in execution_env.items():
        if key in ("DGPP_ENGRAM_PACKED_DIR", "DGPP_EXL3_RESIDENCY_TRACE"):
            if not isinstance(value, str) or (value and not re.fullmatch(r"(?:/|~/)[A-Za-z0-9_./+@=-]+", value)):
                raise ValueError(f"{key} must be empty or an absolute or ~/ path")
            continue
        if key == "DGPP_JOURNAL_BUSY_US":
            if not str(value).isascii() or not str(value).isdecimal() or not 0 <= int(value) <= 1000:
                raise ValueError("DGPP_JOURNAL_BUSY_US must be an integer in [0, 1000]")
            continue
        if key == "DGPP_MEMORY_HEADROOM_MIB":
            if not isinstance(value, (str, int)) or not str(value).isascii() or not str(value).isdecimal() or not 1024 <= int(value) <= 16384:
                raise ValueError("DGPP_MEMORY_HEADROOM_MIB must be an integer in [1024, 16384]")
            continue
        allowed = {
            "DGPP_EXL3_GLOBAL_LRU": ("0", "1", "decode75"),
            "DGPP_ENGRAM_RESIDENT_SCALES": ("0", "1", "packed3"),
            "DGPP_ENGRAM_ROW_CACHE_LOG2": ("18", "19", "20", "21"),
            "DGPP_EXL3_PREFILL_SHORT_TILES": ("0", "1", "2"),
            "DGPP_MX_ROUTE_TILES": ("grouped", "paired", "direct", "adaptive"),
            "DGPP_EXPERT_POOL_VMM": ("off", "plain", "compressed"),
            "DGPP_MX_PACKET": ("0", "1", "admit"),
            "DGPP_MX_PACKET_DIRECT": ("0", "1", "v1", "b12x"),
            "DGPP_B12X_SIX_ROW_BLOCKS": ("32", "40"),
            "DGPP_DSV41_SPARSE_GRAMMAR": ("0", "1", "2"),
            "DGPP_DSV41_GPU_CANDIDATES": ("0", "1", "2", "3"),
            "DGPP_EXPERT_DEMAND_SIGNAL": ("0", "1", "2"),
            "DGPP_CSA2_WIDE_VERIFY": ("0", "1", "2", "3"),
            "DGPP_EXL3_FUSED_DOWN_ROTATION": ("0", "1", "2"),
            "DGPP_DSV41_DRAFT_CANDIDATES": ("0", "1", "2"),
            "DGPP_DSV41_VERIFY_HEAD": ("0", "1", "shadow"),
            "DGPP_DSV41_PAGED_GRAPH_LIMIT": ("8", "16", "32"),
            "DGPP_CSA2_SOURCE_MMA": ("0", "1", "2"),
            "DGPP_DSV41_ADAPT_NEURAL_DEPTH": ("0", "1", "2", "3", "4", "5"),
            "DGPP_EXPERT_DIRECT_NATIVE_ADMISSION": ("0", "1", "2"),
            "DGPP_EAGER_PICK_TRANSPORT": ("host", "stream", "gather", "stream-gather"),
            "DGPP_DSV41_LOOKUP_ALTERNATE": ("0", "shadow", "1"),
            "DGPP_DSV41_PICK_PREFETCH_MIB": tuple(str(n) for n in range(65)),
            "CUDA_MODULE_LOADING": ("EAGER", "LAZY"),
            "CUDA_DEVICE_MAX_CONNECTIONS": tuple(str(n) for n in range(1, 33)),
            "DGPP_EXPERT_PREFILL_ADJACENT_READS": tuple(str(n) for n in range(1, 17)),
            "DGPP_EXPERT_ADJACENT_READS": tuple(str(n) for n in range(1, 17)),
            "DGPP_EXPERT_ROUTER_ROWS": ("1", "2", "4"),
            "DGPP_EXPERT_SHARED_BLOCKS": tuple(str(n) for n in range(129)),
            "DGPP_DSV41_EARLY_DRAFT_INPUT": ("0", "1", "2"),
            "DGPP_DSV41_ASYNC_DRAFT_APPEND": ("0", "1", "2"),
            "DGPP_DSV41_DRAFT_OUTPUTS": ("full", "head", "confidence", "chain", "compact"),
            "DGPP_DSV41_PAGED_PDL": ("0", "1", "2", "3"),
            "DGPP_DSV41_FFN_LOOKAHEAD": ("0", "1", "2", "3", "4", "5", "6"),
            "DGPP_DSV41_ROUTER_PREFETCH_KIB": tuple(str(n) for n in range(0, 3841, 256)),
            "DGPP_DSV41_SHARED_PREFETCH_PROJECTIONS": ("0", "1", "2", "3"),
            "DGPP_DSV41_MX_WOB_DECODE": ("0", "1", "2", "exact"),
            "DGPP_DSV41_MARKOV_CACHE": ("0", "64", "256"),
            "DGPP_DSV41_MARKOV_LAYOUT": ("0", "1", "2", "3"),
            "DGPP_EXL3_QKV_PAIR": ("0", "1", "2"),
            "DGPP_DSV41_MX_DRAFT_HEAD": ("0", "1", "2"),
            "DGPP_DSV41_ATTENTION_LOOKAHEAD": ("0", "1", "2"),
            "DGPP_EXPERT_READY_WORKER": ("0", "1", "2"),
            "DGPP_CSA2_PREFILL_SPLITS": ("1", "2", "4"),
            "DGPP_CSA2_WIDE_DECODE_SPLITS": ("0", "8"),
            "DGPP_DSV41_BATCH_DRAFT_DEPTH": ("0", "1", "2", "3", "4", "5"),
            "DGPP_DSV41_BATCH_DRAFT_MIN_DEPTH": ("1", "2"),
            "DGPP_MX_FUSED_ACTIVATION": ("0", "1", "2", "3"),
            "DGPP_MOE_MX_NATIVE_PREFILL": ("0", "1", "2", "3"),
            "DGPP_MOE_MX_NATIVE_TILE_ROWS": ("64", "128"),
            "DGPP_MOE_MX_NATIVE_STAGES": ("2", "3"),
            "DGPP_DSV41_NATIVE_FP8_PREFILL": ("0", "1", "2"),
        }.get(key, ("0", "1"))
        if not isinstance(value, str) or value not in allowed:
            raise ValueError(f"invalid deployment execution switch {key}: expected {allowed}")
    nvme = cfg.get("nvme_cache", {})
    if not isinstance(nvme, dict) or set(nvme) - {"enabled", "path", "capacity_gib", "min_tokens",
                                                   "chunk_mib", "max_ops", "reserve_gib", "persist",
                                                   "allow_buffered", "op_timeout_s", "reuse_binding", "required_mount"}:
        raise ValueError("nvme_cache may only contain enabled, path, capacity_gib, min_tokens, chunk_mib, "
                         "max_ops, reserve_gib, persist, allow_buffered, op_timeout_s, reuse_binding and required_mount")
    required_mount = nvme.get("required_mount", "")
    if (not isinstance(required_mount, str) or "\0" in required_mount
            or (required_mount and not required_mount.startswith("/"))):
        raise ValueError("nvme_cache.required_mount must be empty or an absolute mountpoint path")
    if "persist" in nvme and not isinstance(nvme["persist"], bool):
        raise ValueError("nvme_cache.persist must be true or false")
    if "allow_buffered" in nvme and not isinstance(nvme["allow_buffered"], bool):
        raise ValueError("nvme_cache.allow_buffered must be true or false")
    if "op_timeout_s" in nvme and (type(nvme["op_timeout_s"]) is not int or not 0 <= nvme["op_timeout_s"] <= 86400):
        raise ValueError("nvme_cache.op_timeout_s must be an integer number of seconds from 0 to 86400")
    if "chunk_mib" in nvme and (type(nvme["chunk_mib"]) is not int or not 4 <= nvme["chunk_mib"] <= 4096):
        raise ValueError("nvme_cache.chunk_mib must be an integer from 4 to 4096 MiB")
    if "max_ops" in nvme and (type(nvme["max_ops"]) is not int or not 1 <= nvme["max_ops"] <= 256):
        raise ValueError("nvme_cache.max_ops must be an integer from 1 to 256")
    if "reserve_gib" in nvme and (isinstance(nvme["reserve_gib"], bool)
                                 or not isinstance(nvme["reserve_gib"], (int, float))
                                 or nvme["reserve_gib"] < 0):
        raise ValueError("nvme_cache.reserve_gib must be a non-negative number of GiB")
    if "enabled" in nvme and not isinstance(nvme["enabled"], bool):
        raise ValueError("nvme_cache.enabled must be true or false")
    if "path" in nvme and (not isinstance(nvme["path"], str) or not nvme["path"]):
        raise ValueError("nvme_cache.path must be a non-empty directory path")
    if "capacity_gib" in nvme and (isinstance(nvme["capacity_gib"], bool)
                                  or not isinstance(nvme["capacity_gib"], (int, float))
                                  or nvme["capacity_gib"] < 0):
        raise ValueError("nvme_cache.capacity_gib must be a non-negative number of GiB")
    if "min_tokens" in nvme and (type(nvme["min_tokens"]) is not int or nvme["min_tokens"] < 0):
        raise ValueError("nvme_cache.min_tokens must be a non-negative integer")
    if nvme.get("enabled") and not nvme.get("capacity_gib"):
        raise ValueError("nvme_cache.capacity_gib must be positive when nvme_cache.enabled is true")
    reuse = nvme.get("reuse_binding", "")
    if not isinstance(reuse, str) or (reuse and
            (len(reuse) != 16 or any(c not in "0123456789abcdef" for c in reuse))):
        raise ValueError("nvme_cache.reuse_binding must be an existing binding (16 lowercase hexadecimal digits)")
    if reuse and (not nvme.get("enabled", False) or not nvme.get("persist", True)):
        raise ValueError("nvme_cache.reuse_binding requires enabled and persist to be true")
    if not isinstance(cfg.get("model"), str) or not cfg["model"]:
        raise ValueError("deployment model must be a non-empty string")
    release_name(cfg.get("release", ""))
    # Any rank count the site has nodes for. What a world actually supports is
    # not ours to assert: the engine rejects a geometry that does not divide by
    # it, and every rank's memory plan refuses a shape that does not fit. Both
    # failures name the model and the number; an allow-list here would only
    # forbid worlds that would have worked.
    if type(cfg.get("world_size")) is not int or cfg["world_size"] < 1:
        raise ValueError("deployment world_size must be a positive integer")
    ports = cfg.get("ports", {})
    if not isinstance(ports, dict) or set(ports) - {"metrics"}:
        raise ValueError("deployment ports may only contain metrics; set fabric and journal ports in .env and HTTP in http.port")
    if "metrics" in ports and (type(ports["metrics"]) is not int or not 0 <= ports["metrics"] <= 65535):
        raise ValueError("ports.metrics must be 0 (off) or an integer in [1, 65535]")
    paths = cfg.get("paths", {})
    if not isinstance(paths, dict) or set(paths) - {"resident_cache"}:
        raise ValueError("deployment paths may only contain resident_cache; move site paths into .env")
    tokenizer = cfg.get("tokenizer", {})
    if not isinstance(tokenizer, dict) or set(tokenizer) - {"word_cache_entries"}:
        raise ValueError("tokenizer may only contain word_cache_entries")
    entries = tokenizer.get("word_cache_entries", 0)
    if type(entries) is not int or not 0 <= entries <= 10000:
        raise ValueError("tokenizer.word_cache_entries must be an integer in [0, 10000]")
    http = cfg.get("http", {})
    if not isinstance(http, dict) or set(http) - {"bind_host", "port", "max_body_bytes", "sse_ping_interval", "stream_flush"}:
        raise ValueError("http may only contain bind_host, port, max_body_bytes, sse_ping_interval and stream_flush")
    if "bind_host" in http:
        http_bind({"DGPP_HTTP_BIND": http["bind_host"]})
    if "port" in http and (type(http["port"]) is not int or not 1 <= http["port"] <= 65535):
        raise ValueError("http.port must be an integer in [1, 65535]")
    if "max_body_bytes" in http and (type(http["max_body_bytes"]) is not int
                                   or not 1 <= http["max_body_bytes"] <= (1 << 63) - 1):
        raise ValueError("http.max_body_bytes must be a positive 64-bit integer byte count")
    if "stream_flush" in http and http["stream_flush"] not in ("pass", "wake"):
        raise ValueError("http.stream_flush must be pass or wake")
    if "sse_ping_interval" in http:
        interval = http["sse_ping_interval"]
        if type(interval) is not int or not (interval == -1 or 1 <= interval <= 2147483647):
            raise ValueError("http.sse_ping_interval must be -1 (disabled) or an integer in [1, 2147483647] seconds")
    return cfg


def selected_nodes(values, world):
    nodes = site_nodes(values)
    if type(world) is not int or world < 1:
        raise ValueError("world size must be a positive integer")
    if world > len(nodes):
        raise ValueError(f"deployment needs {world} nodes, but DGPP_NODES contains only {len(nodes)}")
    return nodes[:world]


def release_name(value):
    if not isinstance(value, str) or (value and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", value)):
        raise ValueError("release must be a version name without path or shell syntax")
    return value


def node_environments(values, nodes=None):
    """Resolve non-secret, per-node settings without expanding remote home paths."""
    nodes = site_nodes(values) if nodes is None else nodes
    common = {key: values[key] for key in NODE_KEYS if values.get(key)}
    if "HF_HUB_CACHE" not in common and values.get("HF_HOME"):
        common["HF_HUB_CACHE"] = values["HF_HOME"].rstrip("/") + "/hub"
    try:
        overrides = json.loads(values.get("DGPP_NODE_OVERRIDES") or "{}")
    except json.JSONDecodeError as error:
        raise ValueError("DGPP_NODE_OVERRIDES must be a JSON object") from error
    if not isinstance(overrides, dict) or set(overrides) - set(site_nodes(values)):
        raise ValueError("DGPP_NODE_OVERRIDES must map configured node names to settings")
    for host, override in overrides.items():
        if not isinstance(override, dict) or set(override) - set(NODE_KEYS):
            raise ValueError(f"invalid node settings for {host}; allowed: {', '.join(NODE_KEYS)}")
    result = []
    for host in nodes:
        env = {**common, **overrides.get(host, {})}
        if any(not isinstance(value, str) or any(c in value for c in "\0\r\n") for value in env.values()):
            raise ValueError(f"node settings for {host} must be single-line strings")
        if "DGPP_NO_SWAP" in env and env["DGPP_NO_SWAP"] not in ("0", "1"):
            raise ValueError(f"DGPP_NO_SWAP for {host} must be 0 or 1")
        devices = env.get("DGPP_ROCE_DEVICES", "").split()
        if len(devices) > 2:
            raise ValueError(f"at most two RoCE devices are supported for {host}")
        if len(set(devices)) != len(devices) or any(not re.fullmatch(r"[A-Za-z0-9_.:-]+", d) for d in devices):
            raise ValueError(f"invalid or duplicate RoCE devices for {host}")
        gids = env.get("DGPP_ROCE_GID_INDICES", "").split()
        if gids and (len(gids) != len(devices) or any(not g.isdigit() or int(g) > 255 for g in gids)):
            raise ValueError(f"RoCE GID indices for {host} must match the device count and be in [0, 255]")
        for key in ("HF_HUB_CACHE", "DGPP_RESIDENT_CACHE_DIR"):
            if env.get(key) and not env[key].startswith(("/", "~/")):
                raise ValueError(f"{key} for {host} must be an absolute or ~/ path")
        result.append(env)
    return result


def http_bind(values):
    value = values.get("DGPP_HTTP_BIND", DEFAULTS["DGPP_HTTP_BIND"])
    if not isinstance(value, str):
        raise ValueError("HTTP bind host must be an IPv4 address string")
    try:
        ipaddress.IPv4Address(value)
    except ipaddress.AddressValueError as error:
        raise ValueError("DGPP_HTTP_BIND must be an IPv4 address (127.0.0.1, a local LAN address, or 0.0.0.0)") from error
    return value


def rank_environment(rank, values=None):
    values = settings() if values is None else values
    environments = node_environments(values)
    if not 0 <= rank < len(environments):
        raise ValueError("rank is outside DGPP_NODES")
    return environments[rank]


def cache_environment(values=None, rank=0):
    """Site cache defaults plus a node override, for local preparation tools."""
    values = settings() if values is None else values
    return {**values, **(rank_environment(rank, values) if values.get("DGPP_NODES") else {})}


def server_config(cfg):
    """Keep launcher-only policy out of the engine's strict JSON schema."""
    return {**cfg, "node_env": [
        {key: value for key, value in env.items()
         if key not in ("DGPP_NO_SWAP", "DGPP_RESIDENT_CACHE_VERIFY", *DEPLOYMENT_ENV_KEYS)}
        for env in cfg["node_env"]]}


def shell_prefix(env):
    assignments = []
    for key, value in sorted(env.items()):
        # Expand a remote user's home on the remote shell, not the head.
        quoted = '"$HOME"/' + shlex.quote(value[2:]) if value.startswith("~/") else shlex.quote(value)
        assignments.append(f"{key}={quoted}")
    return "env " + " ".join(assignments)


def resolve_config(path, values=None):
    values = settings() if values is None else values
    cfg = deployment(path)
    cfg["nodes"] = selected_nodes(values, cfg.pop("world_size"))
    cfg["ssh_user"] = ssh_user(values)
    deployment_ports = cfg.get("ports", {})
    cfg["ports"] = {name: port(values, name) for name in ("http", "fabric", "journal")}
    if cfg["ports"]["fabric"] == cfg["ports"]["journal"]:
        raise ValueError("DGPP_FABRIC_PORT and DGPP_JOURNAL_PORT must differ")
    cfg["paths"] = {**cfg.get("paths", {}), **site_paths(values)}
    cfg["http"] = {"bind_host": http_bind(values), "port": cfg["ports"]["http"], **cfg.get("http", {})}
    cfg["ports"]["http"] = cfg["http"]["port"]
    if len(cfg["nodes"]) > 1 and len(set(cfg["ports"].values())) != 3:
        raise ValueError("HTTP, fabric, and journal ports must differ for multi-node deployments")
    if "metrics" in deployment_ports:
        metrics = deployment_ports["metrics"]
        if metrics in (cfg["ports"]["fabric"], cfg["ports"]["journal"]):
            raise ValueError("ports.metrics must differ from the fabric and journal ports")
        cfg["ports"]["metrics"] = metrics
    execution_env = cfg.pop("environment", {})
    cfg["node_env"] = [{**execution_env, **node} for node in node_environments(values, cfg["nodes"])]
    return cfg


def deployment_id(path):
    return hashlib.sha256(str(Path(path).resolve()).encode()).hexdigest()[:16]


def run_paths(path, values=None, log_dir=None):
    values = settings() if values is None else values
    paths = site_paths(values)
    suffix = "/deployments/" + deployment_id(path)
    paths["stage_dir"] = paths["stage_dir"].rstrip("/") + suffix
    paths["log_dir"] = str(log_dir) if log_dir else paths["log_dir"].rstrip("/") + suffix
    return paths


def default_host():
    values = settings()
    path = config_path(values)
    bind = deployment(path).get("http", {}).get("bind_host", http_bind(values)) if Path(path).exists() else http_bind(values)
    return site_nodes(values)[0] if bind == "0.0.0.0" else bind


def http_port(values=None):
    values = settings() if values is None else values
    path = config_path(values)
    return deployment(path).get("http", {}).get("port", port(values, "http")) if Path(path).exists() else port(values, "http")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("shell", "config", "nodes", "head", "client-host", "peers", "user", "http-port", "resolve", "rank-prefix", "run-rank", "require-peers", "world", "model", "log-dir", "stage-dir"))
    parser.add_argument("--config", type=config_argument)
    parser.add_argument("--world", type=int)
    parser.add_argument("--rank", type=int, default=0)
    argv = sys.argv[1:]
    command = []
    if "--" in argv:
        at = argv.index("--")
        argv, command = argv[:at], argv[at + 1:]
    args = parser.parse_args(argv)
    values = settings()
    path = args.config or config_path(values)
    if args.command == "shell":
        site_paths(values)
        ssh_user(values)
        http_bind(values)
        ports = {name: port(values, name) for name in ("http", "fabric", "journal")}
        if ports["fabric"] == ports["journal"]:
            raise ValueError("DGPP_FABRIC_PORT and DGPP_JOURNAL_PORT must differ")
        if "DGPP_CLUSTER_CONFIG" in values:
            values["DGPP_CLUSTER_CONFIG"] = config_path(values)
        if "DGPP_ENV_FILE" in os.environ:
            values["DGPP_ENV_FILE"] = str(Path(os.environ["DGPP_ENV_FILE"]).expanduser().resolve())
        # NUL-delimited pairs let Bash assign literal values without eval.
        for key, value in values.items():
            sys.stdout.buffer.write(key.encode() + b"\0" + value.encode() + b"\0")
    elif args.command == "config":
        print(path)
    elif args.command == "head":
        print(site_nodes(values)[0])
    elif args.command == "client-host":
        print(default_host())
    elif args.command in ("log-dir", "stage-dir"):
        print(run_paths(path, values, os.environ.get("DGPP_SERVE_LOG"))[args.command.replace("-", "_")])
    elif args.command == "model":
        print(deployment(path)["model"])
    elif args.command == "rank-prefix":
        print(shell_prefix(rank_environment(args.rank, values)))
    elif args.command == "run-rank":
        if not command:
            parser.error("run-rank needs -- COMMAND [ARGS...]")
        env = dict(os.environ)
        env.update({key: os.path.expanduser(value) for key, value in rank_environment(args.rank, values).items()})
        os.execvpe(command[0], command, env)
    elif args.command == "require-peers":
        actual = deployment(path)["world_size"]
        if actual < 2:
            raise ValueError(f"this procedure requires a world with peers; selected deployment has world_size={actual}")
    elif args.command == "world":
        print(deployment(path)["world_size"])
    elif args.command == "user":
        print(ssh_user(values))
    elif args.command == "http-port":
        print(http_port(values))
    elif args.command == "resolve":
        print(json.dumps(server_config(resolve_config(path, values)), indent=2))
    else:
        world = args.world if args.world is not None else deployment(path)["world_size"]
        nodes = selected_nodes(values, world)
        print(" ".join(nodes[1:] if args.command == "peers" else nodes))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        print(f"site configuration: {error}", file=sys.stderr)
        sys.exit(2)
