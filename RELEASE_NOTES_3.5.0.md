# Penny Royal 3.5.0

**Flash-Next remains the default.** You can now run [LeChonk Nano](configs/pennyroyal/LECHONK.md)
natively on one RTX PRO 6000 Blackwell. Both models use the same
installation. Choose a launcher when you start the server.

## What changed

- **LeChonk Nano** runs the official NemoChonk Nano 95B A7B Preview with its
  own NEXTN draft, FP8 cache and vision. Its sparse index picks the context
  entries worth reading. At one request, the GPU can run the four verification
  searches independently. An optional 64K token map narrows the draft vocabulary.
- **Launch settings** are together in one editable `sglang serve` command per model.
  Change the request limit and Mamba slots independently. Leave the token
  cap unset for automatic KV sizing. Existing Flash-Next settings still work.
- **Disk cache** used to age frequently read prefixes by their original write time.
  NIXL FILE now refreshes the page group in the background after a complete
  restore. This helps keep the start of a conversation available under pressure.
  The Rust cache tree also accepts the scale counts in restore acknowledgments.
- **Client history** keeps standalone Codex page selections in place when
  real tool calls and results share the conversation. Nano assigns distinct
  IDs to repeated calls. When two tools finish out of order, Nano keeps
  each image with its result. [Codex and Claude Code settings](CONFIGURATION.md#codex-and-claude-code)
- **Media** adds inline GIF and WebP, using the first frame for animations.
  Builds with [FFmpeg support](BUILD.md#optional-video-support) can sample video
  in Chat Completions. Flash-Next sees frame pairs. Nano sees timestamped stills.
  Audio is ignored.

## What we tested

On one 96 GB RTX PRO 6000, both models ran Codex, Claude Code, Open WebUI
and Pi. We resumed conversations, used tool results and replayed page
selections. After a restart each model restored more than 63,000 tokens
from disk, answered a question about an edited passage and still recovered
the original answer.

On one uncached **1,000,000-token** prompt Nano found all three keys.
Native prefill took **84.09 seconds**. The first token arrived over the
network after **85.30 seconds**. All 18 Flash-Next and 19 Nano generation
requests in the concurrency runs finished naturally. Both models scored
25/30 on automatic tool checks. [Results, test limits and reuse](RESULTS.md#penny-royal-350)

On both models, Claude Code read a JPEG and Codex replayed a page image.
Messages token counts matched fresh and cached input combined.
Nano uses the native single-GPU launcher. The container serves Flash-Next.
We checked Flash-Next two-GPU launch settings on CPU. [Other limits](LIMITATIONS.md)

## Update

- **[Native](BUILD.md#update-an-existing-install).** From 3.3.x install
  `mistral-common==1.13.0` and rebuild the Rust HTTP server and cache tree.
  Keep the working FlashInfer SM120 build and W4 libraries. Install the
  FFmpeg development headers before building if you want video.
- **[Docker](docker/pennyroyal/README.md#start-and-verify).** Use
  `ghcr.io/jpezzulli/sglang-rtxpro6000:v3.5.0` with matching host launch
  files. Regenerate into a new folder and retain your paths and settings.
  On WSL2, keep the [pinned host memory setting](RUN.md#wsl2-host-memory-workaround)
  if you already use it.

Thanks to [lihong (@leehom0123)](https://github.com/leehom0123) for inline
GIF and WebP, Paulo for the [two-GPU cache investigation](https://github.com/jpezzulli/pennyroyal/issues/217#issuecomment-7888411506)
and the users who [asked for video in Rust](https://github.com/jpezzulli/pennyroyal/issues/358).
[LeChonk credits](configs/pennyroyal/LECHONK.md#credits) · [Release record](release-3.5.0.json) · [3.3.1 notes](RELEASE_NOTES_3.3.1.md)

<details>
<summary>Pull requests by area</summary>

- **Client history, tools and media** [#327](https://github.com/jpezzulli/pennyroyal/pull/327) · [#344](https://github.com/jpezzulli/pennyroyal/pull/344) · [#352](https://github.com/jpezzulli/pennyroyal/pull/352) · [#353](https://github.com/jpezzulli/pennyroyal/pull/353) · [#359](https://github.com/jpezzulli/pennyroyal/pull/359) · [#407](https://github.com/jpezzulli/pennyroyal/pull/407) · [#422](https://github.com/jpezzulli/pennyroyal/pull/422) · [#429](https://github.com/jpezzulli/pennyroyal/pull/429) · [#431](https://github.com/jpezzulli/pennyroyal/pull/431)
- **Nano model, sparse attention and prefix reuse** [#334](https://github.com/jpezzulli/pennyroyal/pull/334) · [#337](https://github.com/jpezzulli/pennyroyal/pull/337) · [#338](https://github.com/jpezzulli/pennyroyal/pull/338) · [#339](https://github.com/jpezzulli/pennyroyal/pull/339) · [#340](https://github.com/jpezzulli/pennyroyal/pull/340) · [#341](https://github.com/jpezzulli/pennyroyal/pull/341) · [#342](https://github.com/jpezzulli/pennyroyal/pull/342) · [#343](https://github.com/jpezzulli/pennyroyal/pull/343) · [#345](https://github.com/jpezzulli/pennyroyal/pull/345) · [#348](https://github.com/jpezzulli/pennyroyal/pull/348) · [#349](https://github.com/jpezzulli/pennyroyal/pull/349) · [#350](https://github.com/jpezzulli/pennyroyal/pull/350) · [#354](https://github.com/jpezzulli/pennyroyal/pull/354) · [#355](https://github.com/jpezzulli/pennyroyal/pull/355) · [#356](https://github.com/jpezzulli/pennyroyal/pull/356) · [#357](https://github.com/jpezzulli/pennyroyal/pull/357)
- **NEXTN, replay and FR-Spec** [#360](https://github.com/jpezzulli/pennyroyal/pull/360) · [#361](https://github.com/jpezzulli/pennyroyal/pull/361) · [#362](https://github.com/jpezzulli/pennyroyal/pull/362) · [#363](https://github.com/jpezzulli/pennyroyal/pull/363) · [#368](https://github.com/jpezzulli/pennyroyal/pull/368) · [#369](https://github.com/jpezzulli/pennyroyal/pull/369) · [#372](https://github.com/jpezzulli/pennyroyal/pull/372) · [#373](https://github.com/jpezzulli/pennyroyal/pull/373) · [#374](https://github.com/jpezzulli/pennyroyal/pull/374) · [#375](https://github.com/jpezzulli/pennyroyal/pull/375) · [#376](https://github.com/jpezzulli/pennyroyal/pull/376) · [#378](https://github.com/jpezzulli/pennyroyal/pull/378) · [#379](https://github.com/jpezzulli/pennyroyal/pull/379) · [#385](https://github.com/jpezzulli/pennyroyal/pull/385) · [#392](https://github.com/jpezzulli/pennyroyal/pull/392) · [#393](https://github.com/jpezzulli/pennyroyal/pull/393) · [#395](https://github.com/jpezzulli/pennyroyal/pull/395) · [#398](https://github.com/jpezzulli/pennyroyal/pull/398) · [#419](https://github.com/jpezzulli/pennyroyal/pull/419) · [#420](https://github.com/jpezzulli/pennyroyal/pull/420)
- **SM120 expert and recurrent kernels** [#364](https://github.com/jpezzulli/pennyroyal/pull/364) · [#365](https://github.com/jpezzulli/pennyroyal/pull/365) · [#366](https://github.com/jpezzulli/pennyroyal/pull/366) · [#367](https://github.com/jpezzulli/pennyroyal/pull/367) · [#371](https://github.com/jpezzulli/pennyroyal/pull/371) · [#377](https://github.com/jpezzulli/pennyroyal/pull/377) · [#380](https://github.com/jpezzulli/pennyroyal/pull/380) · [#381](https://github.com/jpezzulli/pennyroyal/pull/381) · [#382](https://github.com/jpezzulli/pennyroyal/pull/382) · [#383](https://github.com/jpezzulli/pennyroyal/pull/383) · [#384](https://github.com/jpezzulli/pennyroyal/pull/384) · [#386](https://github.com/jpezzulli/pennyroyal/pull/386) · [#387](https://github.com/jpezzulli/pennyroyal/pull/387) · [#388](https://github.com/jpezzulli/pennyroyal/pull/388) · [#389](https://github.com/jpezzulli/pennyroyal/pull/389) · [#390](https://github.com/jpezzulli/pennyroyal/pull/390) · [#391](https://github.com/jpezzulli/pennyroyal/pull/391) · [#394](https://github.com/jpezzulli/pennyroyal/pull/394) · [#396](https://github.com/jpezzulli/pennyroyal/pull/396) · [#397](https://github.com/jpezzulli/pennyroyal/pull/397) · [#399](https://github.com/jpezzulli/pennyroyal/pull/399) · [#400](https://github.com/jpezzulli/pennyroyal/pull/400) · [#424](https://github.com/jpezzulli/pennyroyal/pull/424) · [#426](https://github.com/jpezzulli/pennyroyal/pull/426) · [#427](https://github.com/jpezzulli/pennyroyal/pull/427)
- **Memory and disk persistence** [#411](https://github.com/jpezzulli/pennyroyal/pull/411) · [#412](https://github.com/jpezzulli/pennyroyal/pull/412) · [#413](https://github.com/jpezzulli/pennyroyal/pull/413) · [#414](https://github.com/jpezzulli/pennyroyal/pull/414) · [#416](https://github.com/jpezzulli/pennyroyal/pull/416) · [#421](https://github.com/jpezzulli/pennyroyal/pull/421) · [#425](https://github.com/jpezzulli/pennyroyal/pull/425) · [#428](https://github.com/jpezzulli/pennyroyal/pull/428)
- **Setup, dependencies and diagnostics** [#330](https://github.com/jpezzulli/pennyroyal/pull/330) · [#332](https://github.com/jpezzulli/pennyroyal/pull/332) · [#333](https://github.com/jpezzulli/pennyroyal/pull/333) · [#335](https://github.com/jpezzulli/pennyroyal/pull/335) · [#347](https://github.com/jpezzulli/pennyroyal/pull/347) · [#351](https://github.com/jpezzulli/pennyroyal/pull/351) · [#370](https://github.com/jpezzulli/pennyroyal/pull/370) · [#401](https://github.com/jpezzulli/pennyroyal/pull/401) · [#402](https://github.com/jpezzulli/pennyroyal/pull/402) · [#403](https://github.com/jpezzulli/pennyroyal/pull/403) · [#404](https://github.com/jpezzulli/pennyroyal/pull/404) · [#405](https://github.com/jpezzulli/pennyroyal/pull/405) · [#406](https://github.com/jpezzulli/pennyroyal/pull/406) · [#408](https://github.com/jpezzulli/pennyroyal/pull/408) · [#409](https://github.com/jpezzulli/pennyroyal/pull/409) · [#410](https://github.com/jpezzulli/pennyroyal/pull/410) · [#415](https://github.com/jpezzulli/pennyroyal/pull/415) · [#417](https://github.com/jpezzulli/pennyroyal/pull/417) · [#423](https://github.com/jpezzulli/pennyroyal/pull/423) · [#430](https://github.com/jpezzulli/pennyroyal/pull/430) · [#432](https://github.com/jpezzulli/pennyroyal/pull/432)
- **Release and contributor guides** [#326](https://github.com/jpezzulli/pennyroyal/pull/326) · [#329](https://github.com/jpezzulli/pennyroyal/pull/329) · [#331](https://github.com/jpezzulli/pennyroyal/pull/331) · [#336](https://github.com/jpezzulli/pennyroyal/pull/336)

</details>
