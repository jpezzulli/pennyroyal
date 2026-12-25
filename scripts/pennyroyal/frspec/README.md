# LeChonk 64K FR-Spec maps

This offline tool reproduces the draft vocabulary used for the LeChonk Nano
measurements. It needs PyTorch, the local model's `params.json` and `tekken.json`,
and the [32K seed from Joshua8-AI/elena](https://github.com/Joshua8-AI/elena/blob/3378e7ab5de51191c729301e6d34b721c54c7536/config/frspec-hot-32k.pt).
The builder checks the exact seed and Tekken v15 file bytes before
building the map. Even a reformatted `tekken.json` will fail this check.
The official `mistralai/NemoChonk-Nano-95B-A7B-Preview` checkpoint used for
3.5.0 and the earlier `synthetic0x/NemoChonk-Nano-95B-A7B-Heretic` fixture
have the same checked tokenizer digest. Flash-Next uses a different map.

From the repository root, set `MODEL` to the local LeChonk checkpoint.
If the seed is already available, skip the download.

```bash
curl -fL --no-clobber --output frspec-hot-32k.pt \
  https://raw.githubusercontent.com/Joshua8-AI/elena/3378e7ab5de51191c729301e6d34b721c54c7536/config/frspec-hot-32k.pt
python scripts/pennyroyal/frspec/build_lechonk_token_map.py \
  --model "$MODEL" \
  --seed-map frspec-hot-32k.pt \
  --output lechonk-64k.pt
```

Use a fresh output path. The builder writes `lechonk-64k.pt` and
`lechonk-64k.manifest.json`. For the [Nano launcher](../../../configs/pennyroyal/LECHONK.md) or a direct `sglang serve` launch with
`--speculative-algorithm NEXTN`, add
`--speculative-token-map /path/to/lechonk-64k.pt`.
Only the draft vocabulary is restricted. The target verifies proposals
with its full vocabulary.

The map retains all 32,768 seed IDs. It adds 462 missing Tekken tokens
that represent one to three ASCII digits, including leading zeroes,
then fills the remaining 32,306 slots by increasing vocabulary rank.
The result is sorted by token ID. The SHA-256 of the ordered IDs encoded
as a compact JSON array is `68494c7325322801f3f33ec8c59c0bc9acf0ab948cd693edbdda8673b26884a0`.
Use this digest to compare maps across PyTorch versions, which can
serialize the same list differently.

## Coding candidate for 3.5

The proposed map gives more draft slots to tokens that recur in source code.
The command above still builds the map used for the 3.5 measurements.
We propose recommending the coding map if it improves coding performance
while preserving throughput and answer quality on mixed workloads.

Use the same checkpoint and seed with a separate output filename.

```bash
python scripts/pennyroyal/frspec/build_lechonk_token_map.py \
  --model "$MODEL" \
  --seed-map frspec-hot-32k.pt \
  --variant coding \
  --output lechonk-coding-64k.pt
```

Check `ids_sha256` in `lechonk-coding-64k.manifest.json` against
`9d2b42a59017c5c2d9a4fe364e50cbc21fa85aa703f1ebc873c2bb88305a18bb`.
To try this map, pass `--speculative-token-map /path/to/lechonk-coding-64k.pt`.
To switch back, use the original `lechonk-64k.pt` path. Neither map changes
the 262,144-token vocabulary available to the target model.

The [pinned exchanges](lechonk-coding-64k-v1.json) replace 1,877 of the
original rank-filled IDs while retaining the entire seed and all 1,110
short numeric tokens. The builder applies these exchanges offline. It
doesn't need a source checkout history or any conversation data.

The selection used 469,590 token occurrences from distinct lines added
to Penny Royal's production source. It preserved every baseline ID seen
in those lines and added missing IDs seen at least three times. The
remaining 30,429 slots follow Tekken rank. Examples of added tokens include
`_kernel`, `_scale` and `torch`.
