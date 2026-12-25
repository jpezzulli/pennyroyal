# LeChonk 64K FR-Spec map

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
