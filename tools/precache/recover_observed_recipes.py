import argparse
from collections import Counter
import ctypes
import ctypes.util
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile


MANIFEST_HEADER = "# kyty pipeline manifest v1"
USE_HEADER = "# kyty shader use order v1"
STAGE_KEYS = ("v", "h", "d", "p")
FLOAT_KEYS = {f"f{stage}" for stage in STAGE_KEYS}
GENERIC_CURSOR = {"vs": "33", "mesh": "33", "ps": "19"}
GENERIC_CLEAR = {"rb", "rs", "sb", "si", "ss", "fn"}
NATIVE_SAVE = re.compile(
    r"^Pipeline manifest: wrote ([^\n]+?\.kpm) \((\d+) modules, (\d+) pipelines, [^\n]*?; "
    r"(\d+) modules and (\d+) pipelines new in this session;",
    re.MULTILINE,
)
CACHE_STEM = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")
DEVICE_NAME = re.compile(r"(?i:aux|con|nul|prn|com[0-9]|lpt[0-9])")


def fields(words):
    return {key: value for key, _, value in (word.partition("=") for word in words)}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class Module:
    stage: str
    values: dict
    line: str


def parse_manifest(data):
    lines = data.decode("utf-8").splitlines()
    if not data.endswith(b"\n") or not lines or lines[0] != MANIFEST_HEADER:
        raise ValueError("Unsupported or incomplete module manifest")
    modules, pipelines, layouts = {}, [], {}
    for line in lines[1:]:
        kind, *tokens = line.split()
        if kind == "M":
            identity, stage, *words = tokens
            if identity in modules:
                raise ValueError(f"Duplicate module ID {identity}")
            modules[identity] = Module(stage, fields(words), line)
        elif kind == "P":
            pipelines.append(line)
        elif kind == "T":
            identity, *_ = tokens
            if identity in layouts:
                raise ValueError(f"Duplicate tessellation layout {identity}")
            layouts[identity] = line
        else:
            raise ValueError(f"Unknown manifest record {kind}")
    return modules, pipelines, layouts


def module_shape(stage, values):
    return stage, tuple(sorted(values.items()))


def pipeline_key(values):
    return tuple(sorted((key, value) for key, value in values.items() if key not in FLOAT_KEYS))


def graphics_projections(values, modules, generic):
    present = [key for key in STAGE_KEYS if key in values]
    capable = [key for key in present if values[key] in generic or "gg" in modules[values[key]].values]
    if len(present) <= 2:
        sizes = range(1, len(capable) + 1)
    else:
        sizes = [len(capable)] if len(capable) == len(present) else []
    for size in sizes:
        for stages in combinations(capable, size):
            candidate = values.copy()
            for key in stages:
                candidate[key] = generic.get(values[key], values[key])
            yield pipeline_key(candidate)


def effective_baseline(modules, pipelines, observed):
    observed_shapes = {module_shape(mod.stage, mod.values): identity for identity, mod in observed.items()}
    generic = {}
    for identity, mod in modules.items():
        if mod.stage not in GENERIC_CURSOR or "gg" in mod.values:
            continue
        values = {key: value for key, value in mod.values.items() if key not in GENERIC_CLEAR}
        values.update(gg="", cur=GENERIC_CURSOR[mod.stage])
        shape = module_shape(mod.stage, values)
        if shape not in observed_shapes:
            raise ValueError(f"Expected baseline generic projection absent for {identity}")
        generic[identity] = observed_shapes[shape]
    variants = set()
    for row in pipelines:
        values = fields(row.split()[1:])
        variants.add(pipeline_key(values))
        variants.update(graphics_projections(values, modules, generic))
    return (modules.keys() | generic.values()) & observed.keys(), variants


def code_identities(path):
    with path.open("rb") as stream:
        file_size = os.fstat(stream.fileno()).st_size
        if stream.read(8) != b"KTYCODE1":
            raise ValueError("Unsupported guest code store")
        identities = set()
        while stream.tell() < file_size:
            raw = stream.read(16)
            if len(raw) != 16:
                raise ValueError("Short guest code header")
            digest, words, length = struct.unpack("<QII", raw)
            if not words or not length or stream.tell() + length > file_size:
                raise ValueError("Invalid guest code record")
            identities.add(f"{digest:016x}")
            stream.seek(length, os.SEEK_CUR)
        return identities


def use_order(path):
    lines = path.read_text(encoding="ascii").splitlines()
    if not lines or lines[0] != USE_HEADER or "S" not in lines[1:]:
        raise ValueError(f"Invalid use-order file {path}")
    hashes = {line for line in lines[1:] if re.fullmatch(r"[0-9a-f]{16}", line)}
    if not hashes or set(lines) - hashes - {USE_HEADER, "S", "T", "W", ""}:
        raise ValueError(f"Invalid use-order records in {path}")
    return hashes


def safe_cache_stem(value):
    if (not CACHE_STEM.fullmatch(value) or value.endswith(".") or ".." in value
            or DEVICE_NAME.fullmatch(value.partition(".")[0])):
        raise argparse.ArgumentTypeError("Expected a single safe cache stem without its extension")
    return value


def shader_hasher(library):
    xxhash = None

    def program_hash(module):
        nonlocal xxhash
        code = module.values["code"]
        if "back" not in module.values:
            return code
        if xxhash is None:
            library_name = str(library.resolve(strict=True)) if library else ctypes.util.find_library("xxhash")
            if library_name is None:
                raise ValueError("Combined shader identities need an xxhash shared library. Supply --xxhash.")
            try:
                xxhash = ctypes.CDLL(library_name).XXH3_64bits
            except AttributeError as error:
                raise ValueError("The xxhash library must export XXH3_64bits") from error
            xxhash.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
            xxhash.restype = ctypes.c_uint64
        pair = struct.pack("<QQ", int(code, 16), int(module.values["back"], 16))
        return f"{xxhash(pair, len(pair)):016x}"

    return program_hash


def recover_observed_recipes(args):
    stem = args.stem
    baseline, observed = args.baseline.resolve(strict=True), args.observed.resolve(strict=True)
    output = args.output.resolve()
    if baseline == observed:
        raise ValueError("Provide separate baseline and observed cache directories")
    if any(output.is_relative_to(cache) for cache in (baseline, observed)):
        raise ValueError("Output must be outside both input cache directories")
    if args.output.is_symlink() or output.exists():
        raise FileExistsError(output)
    exact = baseline / f"{stem}.kpm"
    paths = [baseline / f"{stem}.{kind}.kpm" for kind in ("shared", "compute", "graphics")]
    sidecars = [path for path in paths if path.exists()]
    exact_m, exact_p, exact_t = parse_manifest(exact.read_bytes())
    all_base_m, all_base_p, all_base_t = exact_m.copy(), list(exact_p), exact_t.copy()
    pred_m = {}
    for path in sidecars:
        modules, pipelines, layouts = parse_manifest(path.read_bytes())
        if any(all_base_m[identity] != modules[identity] for identity in all_base_m.keys() & modules.keys()):
            raise ValueError(f"Conflicting baseline module declarations in {path.name}")
        all_base_m.update(modules)
        all_base_p.extend(pipelines)
        all_base_t.update(layouts)
        if path.name == f"{stem}.compute.kpm":
            pred_m = modules
    warm = observed / exact.name
    warm_bytes = warm.read_bytes()
    live_m, live_p, live_t = parse_manifest(warm_bytes)
    log_bytes = args.log.read_bytes()
    snapshots = [tuple(map(int, match.groups()[1:]))
                 for match in NATIVE_SAVE.finditer(log_bytes.decode("utf-8", "replace"))
                 if match[1].replace("\\", "/").rsplit("/", 1)[-1] == exact.name]
    matched = next((row for row in reversed(snapshots) if row[:2] == (len(live_m), len(live_p))), None)
    if matched is None:
        raise ValueError("The observed file has no matching complete native save in this run log")
    native_m, native_p, added_m, added_p = matched
    if any(live_m.get(identity) != mod for identity, mod in all_base_m.items()):
        raise ValueError("The live snapshot does not contain the original baseline module records unmodified")
    baseline_ids, baseline_pipeline_keys = effective_baseline(all_base_m, all_base_p, live_m)
    live_pipeline_keys = {pipeline_key(fields(row.split()[1:])): row for row in live_p}
    if len(live_pipeline_keys) != len(live_p):
        raise ValueError("The live manifest has nonunique graphics identities")
    baseline_keys = baseline_pipeline_keys & live_pipeline_keys.keys()
    if (len(baseline_ids), len(baseline_keys)) != (native_m - added_m, native_p - added_p):
        raise ValueError("Reconstructed effective baseline does not match the runtime's native save counters")
    observed_m = {id_: live_m[id_] for id_ in sorted(live_m.keys() - baseline_ids)}
    observed_p = [live_pipeline_keys[key] for key in sorted(live_pipeline_keys.keys() - baseline_keys)]
    if (len(observed_m), len(observed_p)) != (added_m, added_p):
        raise ValueError("Observed delta does not match the runtime's native save counters")

    output_m = exact_m | observed_m
    output_p = exact_p + observed_p
    output_t = exact_t | {id_: row for id_, row in live_t.items() if id_ not in all_base_t}
    dependencies = {values[key] for row in output_p for values in [fields(row.split()[1:])]
                    for key in STAGE_KEYS if key in values}
    for identity in dependencies - output_m.keys():
        module = live_m.get(identity, all_base_m.get(identity))
        if module is None or module.stage == "cs":
            raise ValueError(f"Missing or unexpected graphics dependency {identity}")
        output_m[identity] = module
    code_path = observed / f"{stem}.code"
    code_dependencies = {module.values[key] for module in (all_base_m | output_m).values()
                         for key in ("code", "back") if key in module.values}
    missing_code = code_dependencies - code_identities(code_path)
    if missing_code:
        raise ValueError(f"Missing {len(missing_code)} guest code records, e.g. {min(missing_code)}")

    use_path = baseline / f"{stem}.use"
    live_use_path = observed / use_path.name
    base_use, live_use = use_order(use_path), use_order(live_use_path)
    selected_use = live_use if args.use == "observed" else base_use
    selected_path = live_use_path if args.use == "observed" else use_path
    program_hash = shader_hasher(args.xxhash)
    old_scope = {program_hash(row) for row in pred_m.values() if row.stage == "cs"} - base_use
    old_scope -= {program_hash(row) for row in exact_m.values()}
    old_scope -= {program_hash(row) for identity, row in all_base_m.items() if identity not in pred_m}
    new_scope = old_scope - selected_use - {program_hash(row) for row in output_m.values()}
    promoted = old_scope - new_scope
    receipt = {
        "baseline_directory": str(baseline),
        "observed_directory": str(observed),
        "native_log": str(args.log.resolve(strict=True)),
        "observed_manifest_sha256": hashlib.sha256(warm_bytes).hexdigest(),
        "effective_native_baseline": {"modules": len(baseline_ids), "graphics_pipelines": len(baseline_keys)},
        "native_snapshot": {"modules": native_m, "graphics_pipelines": native_p},
        "observed_new": {"modules": added_m, "graphics_pipelines": added_p,
                         "modules_by_stage": dict(Counter(row.stage for row in observed_m.values()))},
        "output_exact": {"modules": len(output_m), "graphics_pipelines": len(output_p),
                         "additional_graphics_dependencies": len(dependencies - (exact_m | observed_m).keys()),
                         "tessellation_layouts": len(output_t)},
        "guest_code_dependencies": len(code_dependencies),
        "missing_guest_code": 0,
        "use_file": args.use,
        "base_use_programs": len(base_use),
        "observed_use_programs": len(live_use),
        "selected_use_programs": len(selected_use),
        "old_speculative_programs": len(old_scope),
        "remaining_speculative_programs": len(new_scope),
        "promoted_speculative_programs": sorted(promoted),
        "prediction_rows_for_promoted_programs": sum(program_hash(row) in promoted for row in pred_m.values()),
        "observed_module_ids": sorted(observed_m),
    }
    copied_inputs = {path: sha256(path) for path in (*sidecars, code_path, selected_path)}
    with tempfile.TemporaryDirectory(prefix="observed-recipe-", dir=output.parent) as name:
        staging = Path(name) / "prepared"
        cache = staging / "_PipelineCache"
        cache.mkdir(parents=True)
        manifest_lines = [MANIFEST_HEADER, *(row.line for row in output_m.values()), *output_p, *output_t.values()]
        with (cache / exact.name).open("x", encoding="utf-8", newline="\n") as stream:
            stream.write("\n".join(manifest_lines) + "\n")
        for source, digest in copied_inputs.items():
            destination = cache / source.name
            shutil.copyfile(source, destination)
            if sha256(destination) != digest:
                raise ValueError(f"Input changed during recovery: {source.name}")
        if code_dependencies - code_identities(cache / code_path.name):
            raise ValueError("The staged guest code store is missing dependencies")
        if (use_order(cache / selected_path.name) != selected_use
                or sha256(warm) != receipt["observed_manifest_sha256"]
                or sha256(args.log) != hashlib.sha256(log_bytes).hexdigest()):
            raise ValueError("The saved inputs changed during recovery. Finalize the run before retrying.")
        receipt["files"] = {path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)}
                            for path in sorted(cache.iterdir())}
        (staging / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    print(f"Native baseline {len(baseline_ids)} modules / {len(baseline_keys)} graphics pipelines")
    print(f"Observed additions {added_m} modules / {added_p} graphics pipelines")
    print(f"Checkpoint scope preserves {len(new_scope)} speculative programs and promotes {len(promoted)} observed")
    print(f"Prepared exact recipe inputs in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recover measured portable recipes from a finalized native run.")
    parser.add_argument("--baseline", required=True, type=Path, help="Original split _PipelineCache directory")
    parser.add_argument("--observed", required=True, type=Path, help="Runtime _PipelineCache with saved observations")
    parser.add_argument("--log", required=True, type=Path, help="Actual runtime stderr log with native save counters")
    parser.add_argument("--xxhash", type=Path, help="Native xxhash library used for combined code identities")
    parser.add_argument("--stem", required=True, type=safe_cache_stem, help="Cache filename without its extension")
    parser.add_argument("--output", required=True, type=Path, help="Nonexistent directory for verified inputs")
    parser.add_argument("--use", choices=("baseline", "observed"), default="baseline")
    try:
        recover_observed_recipes(parser.parse_args())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
