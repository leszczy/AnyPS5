import argparse
import hashlib
import json
import os
import re
import struct
import tempfile
from pathlib import Path


PACK = Path(__file__).resolve().parent
CODE_MAGIC = b"KTYCODE1"
RECORD = struct.Struct("<QII")
FUNCTION_REF = re.compile(rb"(?<= fn=)@([0-9a-f]{64})(?=\n)")
CODE_REF = re.compile(rb"(?<= )(?:code|back)=([0-9a-f]{16})(?=\s)")


def safe_stem(value):
    if (not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", value)
            or value.endswith(".") or ".." in value
            or re.fullmatch(r"aux|con|nul|prn|com[0-9]|lpt[0-9]", value.partition(".")[0], re.IGNORECASE)):
        raise argparse.ArgumentTypeError("Expected a single safe cache filename stem")
    return value


def reconstruct_functions(bundle, metadata):
    with bundle.open("rb") as source:
        expected = metadata["bundle"]
        if (os.fstat(source.fileno()).st_size != expected["bytes"]
                or hashlib.file_digest(source, "sha256").hexdigest() != expected["sha256"]):
            raise ValueError("Local shader bundle does not match the game6 recipe pack")
        leaves = []
        for offset, size in metadata["spans"]:
            if offset < 0 or size <= 0 or size % 4 or offset + size > expected["bytes"]:
                raise ValueError("Invalid function range in recipe pack")
            source.seek(offset)
            leaf = source.read(size)
            if len(leaf) != size:
                raise ValueError("Local shader bundle changed during staging")
            leaves.append(leaf)
    functions = {}
    for digest, indices in metadata["functions"].items():
        code = b"".join(leaves[index] for index in indices)
        if hashlib.sha256(code).hexdigest() != digest:
            raise ValueError("Local function bytes do not match the recipe pack")
        functions[digest.encode("ascii")] = "".join(
            f"{word:08x}" for (word,) in struct.iter_unpack("<I", code)).encode("ascii")
    return functions


def portable_inputs(bundle):
    metadata = json.loads((PACK / "pack.json").read_text(encoding="ascii"))
    functions = reconstruct_functions(bundle, metadata)
    files = {}
    for extension, digest in metadata["portable_text_sha256"].items():
        name = "game6" + extension + (".in" if extension == ".kpm" else "")
        data = (PACK / name).read_text(encoding="ascii").encode("ascii")
        if extension == ".kpm":
            data = FUNCTION_REF.sub(lambda match: functions[match[1]], data)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Reconstructed {name} does not match the recipe pack")
        files[extension] = data
    return files


def subset_inventory(inventory, output, order):
    with inventory.open("rb") as source:
        if source.read(len(CODE_MAGIC)) != CODE_MAGIC:
            raise ValueError("Expected a native KTYCODE1 shader inventory")
        file_size = os.fstat(source.fileno()).st_size
        wanted = set(order)
        records = {}
        while (start := source.tell()) < file_size:
            header = source.read(RECORD.size)
            if len(header) != RECORD.size:
                raise ValueError("Truncated shader inventory header")
            key, words, size = RECORD.unpack(header)
            end = source.tell() + size
            if not words or not size or end > file_size:
                raise ValueError("Invalid shader inventory record")
            if key in wanted:
                if key in records:
                    raise ValueError(f"Duplicate required shader inventory record {key:016x}")
                records[key] = start, RECORD.size + size
            source.seek(end)
        missing = wanted - records.keys()
        if missing:
            raise ValueError(f"Local inventory is missing {len(missing)} required code records, including {min(missing):016x}")
        with output.open("xb") as destination:
            destination.write(CODE_MAGIC)
            for key in order:
                offset, length = records[key]
                source.seek(offset)
                data = source.read(length)
                if len(data) != length:
                    raise ValueError("Local shader inventory changed during staging")
                destination.write(data)


def stage_game6_gameplay_recipes(args):
    output = args.output.resolve()
    if args.output.is_symlink() or output.exists():
        raise FileExistsError(output)
    files = portable_inputs(args.bundle)
    order = [int(line, 16) for line in (PACK / "code-records.txt").read_text(encoding="ascii").splitlines()]
    required = {int(digest, 16) for extension, data in files.items()
                if extension.endswith(".kpm") for digest in CODE_REF.findall(data)}
    if len(set(order)) != len(order) or set(order) != required:
        raise ValueError("Recorded code order does not match the recipe dependencies")
    with tempfile.TemporaryDirectory(prefix="game6-recipes-", dir=output.parent) as directory:
        staging = Path(directory) / "prepared"
        cache = staging / "_PipelineCache"
        cache.mkdir(parents=True)
        subset_inventory(args.inventory, cache / (args.stem + ".code"), order)
        for extension, data in files.items():
            (cache / (args.stem + extension)).write_bytes(data)
        staging.rename(output)
    print(f"Prepared {len(order)} local guest code records and four portable inputs in {output}")


def main():
    parser = argparse.ArgumentParser(description="Stage game6 recipes from your local files")
    parser.add_argument("--bundle", required=True, type=Path, help="Matching local shaders.rpf")
    parser.add_argument("--inventory", required=True, type=Path, help="Local native shaders.code inventory")
    parser.add_argument("--stem", required=True, type=safe_stem, help="Versioned cache filename stem")
    parser.add_argument("--output", required=True, type=Path, help="New recipe workspace directory")
    try:
        stage_game6_gameplay_recipes(parser.parse_args())
    except (IndexError, KeyError, OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
