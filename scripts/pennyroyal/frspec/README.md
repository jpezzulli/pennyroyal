# LeChonk 64K FR-Spec maps

The Penny Royal 3.5.4 Nano launchers select the **coding map** by default. Both the native checkout and the image include the 65,536 ordered token IDs. The target still checks all 262,144 tokens. The commands below reproduce the map or build the original variant for comparison.

## Prepare the seed and checkpoint

The offline builder needs PyTorch, the local model's `params.json` and `tekken.json`,
and the [32K seed from Joshua8-AI/elena](https://github.com/Joshua8-AI/elena/blob/3378e7ab5de51191c729301e6d34b721c54c7536/config/frspec-hot-32k.pt).
The builder checks the exact seed and Tekken v15 file bytes before
building the map. Even a reformatted `tekken.json` will fail this check.
The official `mistralai/NemoChonk-Nano-95B-A7B-Preview` and
`synthetic0x/NemoChonk-Nano-95B-A7B-Heretic` checkpoints share the
checked tokenizer digest. The 3.5.0 qualification used the official
checkpoint. Flash-Next uses a different map.

From the repository root, set `MODEL` to the local LeChonk checkpoint.
If the seed is already available, skip the download.

```bash
curl -fL --no-clobber --output frspec-hot-32k.pt \
  https://raw.githubusercontent.com/Joshua8-AI/elena/3378e7ab5de51191c729301e6d34b721c54c7536/config/frspec-hot-32k.pt
```

Use a fresh output path for each map. The builder writes a PyTorch file and
a JSON manifest. Compare `ids_sha256` with the digest for the selected map.
It covers the ordered IDs encoded as a compact JSON array. PyTorch versions
can serialize the same list differently.

## Coding map

We selected this map explicitly for the [December 25 qualification](../../../QUALIFICATION_3.5.0.md#sampling-on-nano).

```bash
python scripts/pennyroyal/frspec/build_lechonk_token_map.py \
  --model "$MODEL" \
  --seed-map frspec-hot-32k.pt \
  --variant coding \
  --output lechonk-coding-64k.pt
```

Check `ids_sha256` in `lechonk-coding-64k.manifest.json` against
`9d2b42a59017c5c2d9a4fe364e50cbc21fa85aa703f1ebc873c2bb88305a18bb`.
The Nano launcher uses this map automatically. You can override it with `--speculative-token-map PATH`. Docker uses a path inside the container. The offline builder retains the original variant when `--variant` is omitted.

The [pinned exchanges](lechonk-coding-64k-v1.json) replace 1,877 of the
original rank-filled IDs while retaining the entire seed and all 1,110
short numeric tokens. The builder applies these exchanges offline. It
doesn't need a source checkout history or any conversation data.

The selection used 469,590 token occurrences from distinct lines added
to Penny Royal's production source. It preserved every baseline ID seen
in those lines and added missing IDs seen at least three times. The
remaining 30,429 slots follow Tekken rank. Examples of added tokens include
`_kernel`, `_scale` and `torch`.

## Original map

The December 24 Nano measurements used this map. Leave out `--variant`
or specify `--variant baseline` to reproduce it.

```bash
python scripts/pennyroyal/frspec/build_lechonk_token_map.py \
  --model "$MODEL" \
  --seed-map frspec-hot-32k.pt \
  --output lechonk-64k.pt
```

To switch back, restart with `--speculative-token-map /path/to/lechonk-64k.pt`.
Remove that switch to return to the bundled coding map.

The map retains all 32,768 seed IDs. It adds 462 missing Tekken tokens
that represent one to three ASCII digits, including leading zeroes,
then fills the remaining 32,306 slots by increasing vocabulary rank.
The result is sorted by token ID. The SHA-256 of the ordered IDs encoded
as a compact JSON array is `68494c7325322801f3f33ec8c59c0bc9acf0ab948cd693edbdda8673b26884a0`.
