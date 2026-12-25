"""Build the deterministic LeChonk FR-Spec token map offline."""

import argparse
import base64
import hashlib
import io
import json
import os
import signal
from contextlib import contextmanager
from pathlib import Path

MAP_SIZE = 65536
VOCAB_SIZE = 262144
SPECIAL_COUNT = 1000
SEED_SIZE = 32768
TEKKEN_SHA256 = "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"
SEED_SHA256 = "c0a0f2a2d2bd97b933271f6b4ecf9fc3df79479adb25664b697e89e85d20e6fc"
IDS_SHA256 = "68494c7325322801f3f33ec8c59c0bc9acf0ab948cd693edbdda8673b26884a0"
CODING_IDS_SHA256 = "9d2b42a59017c5c2d9a4fe364e50cbc21fa85aa703f1ebc873c2bb88305a18bb"
SEED_SOURCE = "Joshua8-AI/elena"
SEED_REVISION = "3378e7ab5de51191c729301e6d34b721c54c7536"
SEED_PATH = "config/frspec-hot-32k.pt"


@contextmanager
def exclusive_open(path, owned):
    previous_handler = signal.getsignal(signal.SIGINT)
    interrupted = False

    def defer_interrupt(_signum, _frame):
        nonlocal interrupted
        interrupted = True

    stream = None
    signal.signal(signal.SIGINT, defer_interrupt)
    try:
        stream = path.open("xb")
        owned.append(path)
        signal.signal(signal.SIGINT, previous_handler)
        if interrupted:
            raise KeyboardInterrupt
        yield stream
    finally:
        try:
            signal.signal(signal.SIGINT, previous_handler)
        finally:
            if stream is not None:
                stream.close()


def select_ids(vocab, seed_ids, special_count, vocab_size, size):
    if len(vocab) != vocab_size - special_count:
        raise ValueError("Tekken vocab size is incompatible with params.json")
    try:
        ordered = sorted(vocab, key=lambda entry: entry["rank"])
        ranks = [entry["rank"] for entry in ordered]
    except (KeyError, TypeError) as exc:
        raise ValueError("invalid Tekken vocab ranks") from exc
    if any(type(rank) is not int for rank in ranks) or ranks != list(range(len(vocab))):
        raise ValueError("Tekken ranks must be unique and contiguous from zero")

    seed = set(seed_ids)
    if len(seed) != len(seed_ids) or any(
        type(token_id) is not int or not 0 <= token_id < vocab_size
        for token_id in seed_ids
    ):
        raise ValueError("seed IDs must be unique and within the model vocabulary")
    if not set(range(special_count)) <= seed:
        raise ValueError("seed does not contain every special token ID")

    digit_ids = set()
    for entry in ordered:
        token_bytes = base64.b64decode(entry["token_bytes"], validate=True)
        if 1 <= len(token_bytes) <= 3 and all(48 <= byte <= 57 for byte in token_bytes):
            digit_ids.add(special_count + entry["rank"])

    chosen = seed | digit_ids
    remaining = size - len(chosen)
    if remaining < 0:
        raise ValueError("mandatory IDs exceed the requested map size")
    for entry in ordered:
        if remaining == 0:
            break
        token_id = special_count + entry["rank"]
        if token_id not in chosen:
            chosen.add(token_id)
            remaining -= 1
    if remaining:
        raise ValueError("not enough Tekken IDs to fill the requested map")

    selected = sorted(chosen)
    if len(selected) != size or any(
        not 0 <= token_id < vocab_size for token_id in selected
    ):
        raise ValueError("selected map has invalid IDs or size")
    return selected, digit_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--seed-map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=("baseline", "coding"), default="baseline")
    args = parser.parse_args()

    manifest_path = args.output.with_suffix(".manifest.json")
    if manifest_path == args.output:
        raise ValueError("output and manifest paths must differ")
    if os.path.lexists(args.output) or os.path.lexists(manifest_path):
        raise FileExistsError("use a fresh map output path")

    import torch

    params = json.loads((args.model / "params.json").read_bytes())
    if params.get("vocab_size") != VOCAB_SIZE:
        raise ValueError("params.json has an incompatible vocab_size")

    tokenizer_bytes = (args.model / "tekken.json").read_bytes()
    tokenizer_sha256 = hashlib.sha256(tokenizer_bytes).hexdigest()
    if tokenizer_sha256 != TEKKEN_SHA256:
        raise ValueError("tekken.json does not match the verified LeChonk vocabulary")
    tokenizer = json.loads(tokenizer_bytes)
    config = tokenizer.get("config", {})
    if (
        config.get("version") != "v15"
        or config.get("default_num_special_tokens") != SPECIAL_COUNT
        or config.get("default_vocab_size") != VOCAB_SIZE
    ):
        raise ValueError("tekken.json has incompatible v15 settings")

    seed_bytes = args.seed_map.read_bytes()
    seed_sha256 = hashlib.sha256(seed_bytes).hexdigest()
    if seed_sha256 != SEED_SHA256:
        raise ValueError("seed map does not match the original Joshua8-AI/elena bytes")
    seed = torch.load(io.BytesIO(seed_bytes), weights_only=True, map_location="cpu")
    if (
        not isinstance(seed, torch.Tensor)
        or seed.dtype != torch.int64
        or seed.shape != (SEED_SIZE,)
    ):
        raise ValueError("seed map must be a 1D 32768-element torch.int64 tensor")
    seed_ids = [int(token_id) for token_id in seed.tolist()]

    selected, digit_ids = select_ids(
        tokenizer["vocab"], seed_ids, SPECIAL_COUNT, VOCAB_SIZE, MAP_SIZE
    )
    new_digit_count = len(digit_ids - set(seed_ids))
    if len(digit_ids) != 1110 or new_digit_count != 462:
        raise ValueError(
            "Tekken digit-token counts do not match the verified vocabulary"
        )

    ids_bytes = json.dumps(selected, separators=(",", ":")).encode()
    ids_sha256 = hashlib.sha256(ids_bytes).hexdigest()
    if ids_sha256 != IDS_SHA256:
        raise ValueError("selected IDs do not match the expected LeChonk map")

    coding_recipe = None
    fill_count = len(selected) - len(seed_ids) - new_digit_count
    if args.variant == "coding":
        coding_recipe = json.loads(
            Path(__file__).with_name("lechonk-coding-64k-v1.json").read_bytes()
        )
        if type(coding_recipe) is not dict or set(coding_recipe) != {
            "variant",
            "baseline_ids_sha256",
            "ids_sha256",
            "selection",
            "promoted_ids",
            "displaced_ids",
        }:
            raise ValueError("invalid coding recipe object")
        if (
            coding_recipe["variant"] != "lechonk-coding-64k-v1"
            or coding_recipe["baseline_ids_sha256"] != IDS_SHA256
            or coding_recipe["ids_sha256"] != CODING_IDS_SHA256
            or type(coding_recipe["selection"]) is not dict
        ):
            raise ValueError("coding recipe does not match the pinned map")
        for key in ("promoted_ids", "displaced_ids"):
            ids = coding_recipe[key]
            if (
                type(ids) is not list
                or len(ids) != 1877
                or any(
                    type(token_id) is not int or not 0 <= token_id < VOCAB_SIZE
                    for token_id in ids
                )
                or ids != sorted(set(ids))
            ):
                raise ValueError("coding exchanges must be sorted unique valid IDs")

        promoted_ids = coding_recipe["promoted_ids"]
        displaced_ids = coding_recipe["displaced_ids"]
        baseline_ids = set(selected)
        promoted = set(promoted_ids)
        displaced = set(displaced_ids)
        if not displaced <= baseline_ids or promoted & baseline_ids:
            raise ValueError("coding exchanges must replace baseline IDs with new IDs")
        selected = sorted((baseline_ids - displaced) | promoted)
        if not (set(seed_ids) | digit_ids) <= set(selected):
            raise ValueError("coding exchanges must retain seed and numeric IDs")
        if (
            len(selected) != MAP_SIZE
            or len(set(selected)) != MAP_SIZE
            or any(
                type(token_id) is not int or not 0 <= token_id < VOCAB_SIZE
                for token_id in selected
            )
        ):
            raise ValueError("coding map has invalid IDs or size")
        baseline_fill = baseline_ids - set(seed_ids) - digit_ids
        fill_count = len(set(selected) & baseline_fill)
        ids_bytes = json.dumps(selected, separators=(",", ":")).encode()
        ids_sha256 = hashlib.sha256(ids_bytes).hexdigest()
        if ids_sha256 != CODING_IDS_SHA256:
            raise ValueError("coding IDs do not match the pinned LeChonk map")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    owned = []
    try:
        with exclusive_open(args.output, owned) as stream:
            torch.save(selected, stream)
        with args.output.open("rb") as stream:
            if torch.load(stream, weights_only=True, map_location="cpu") != selected:
                raise ValueError("saved token map does not match the selected IDs")
        manifest = {
            "model": "LeChonk NemoChonk Nano 95B A7B",
            "model_vocab_size": VOCAB_SIZE,
            "tokenizer": "Tekken v15",
            "tokenizer_vocab_size": VOCAB_SIZE,
            "tokenizer_sha256": tokenizer_sha256,
            "seed_source": SEED_SOURCE,
            "seed_revision": SEED_REVISION,
            "seed_path": SEED_PATH,
            "seed_sha256": seed_sha256,
            "size": len(selected),
            "seed_count": len(seed_ids),
            "special_count": SPECIAL_COUNT,
            "digit_token_count": len(digit_ids),
            "digit_tokens_new": new_digit_count,
            "fill_count": fill_count,
            "recipe": (
                "preserve seed; union exact 1-3 ASCII digit tokens; "
                "fill lowest unused non-special Tekken ranks; sort ascending"
            ),
            "ids_sha256": ids_sha256,
            "map_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        }
        if coding_recipe is not None:
            manifest.update(
                {
                    "variant": coding_recipe["variant"],
                    "baseline_ids_sha256": IDS_SHA256,
                    "exchanged_count": len(promoted_ids),
                    "selection": coding_recipe["selection"],
                    "recipe": (
                        "preserve seed; union exact 1-3 ASCII digit tokens; "
                        "fill lowest unused non-special Tekken ranks; "
                        "apply pinned coding exchanges; sort ascending"
                    ),
                }
            )
        manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode()
        with exclusive_open(manifest_path, owned) as stream:
            stream.write(manifest_bytes)
    except (Exception, KeyboardInterrupt):
        for path in reversed(owned):
            path.unlink()
        raise

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
