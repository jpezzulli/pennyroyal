# Limitations

## Evidence scope

Penny Royal 3.5.4 supports Qwen3.8 Flash-Next ModelOpt NVFP4 and Mistral 5
Nano MXFP4 with native NEXTN on RTX PRO 6000 Blackwell. Use the distributed checkpoint
shards in their original layout. Both models share the same native installation
or prebuilt image. [Evidence by model and rank count](RESULTS.md#configuration-coverage)

| Configuration | Coverage |
|---|---|
| Flash-Next TP1 | Fixed W4, packed scales, FP8 KV and automatic sizing. |
| Flash-Next TP2 | CPU launch checks only in 3.5.0. See [earlier community GPU results](COMMUNITY-RESULTS.md#flash-next-on-two-gpus). |
| Nano TP1 | Fixed W4, B12x, MXFP8 prefill, FP8 KV and the bundled 64K coding map. |
| Nano TP2 | [Native](configs/pennyroyal/LECHONK.md#two-gpus) and [container](docker/pennyroyal/README.md#nano-on-two-gpus) launch settings verified on CPU. |

[3.5.2 results](RESULTS.md#penny-royal-352) separate the live runs, focused tests
and dated reuse. The eight slots share the GPU token pool. The million-token result used a single request.

The 3.5.4 Nano profile defaults to the coding map and fixed W4 with rejection sampling. Run [adaptive NEXTN](configs/pennyroyal/LECHONK.md#choosing-a-width) separately from mapped rejection. Nano changed its disk layout in 3.5.2. The layout stays the same in 3.5.4, but changing revisions can still select a fresh namespace.

[3.5.4 qualification](releases/3.5.4/qualification.md) covers both Rust serving paths and cache recovery under pressure. For HTTPS, [terminate TLS at a reverse proxy](CONFIGURATION.md#serving-requirements). Server TLS options fail before launch.

[3.5.3 qualification](releases/3.5.3/qualification.md) covers both startup paths and Nano structured output. The JSON format constrains the shape of an answer. With very little room to reason, Nano can still give an incorrect value.

### Nano on two GPUs

If only one GPU fails to register the shared cache, its worker retries the same mapping once after one second. After a successful retry, 3.5.3 clears the original CUDA registration error. A persistent failure still stops startup. [Issue #492](https://github.com/jpezzulli/pennyroyal/issues/492) tracks the two-GPU startup and generation check.

We checked the launch commands, rank agreement and shared cache on CPU.
The hardware checks for community runs cover kernel compilation, two-GPU
communication, graph replay, numerical agreement and throughput. Ordinary
decode graph capture is a separate case from fixed W4 verification.

Leave room above the configured host cache budget. Recurrent state stays
private to each rank. Shifting too much of the budget to recurrent state
can leave too little room for aligned KV pages. A startup failure on one
rank after pool setup can leave the other waiting. Check both workers’ logs.
A disk lookup checks the index and scale files only for the contiguous
KV prefix. A missing companion file can shorten that prefix further.

### Client history

Responses is stateless. Keep history in your client. Codex page selections,
tool results and resume passed on both models. Hosted OpenAI search remains
unsupported. Nano v15 tool results carry no ID labels in the rendered prompt.
When results could be confused, call tools sequentially. Match each result
to a real call exactly once. [Client settings](CONFIGURATION.md#codex-and-claude-code)

## Images in chat

Send images [inline or by URL](CONFIGURATION.md#image-urls). Animated GIF and
WebP contribute their first frame. Both models handle images in Chat
Completions, Responses and Messages, including Claude Code Read. Check
[image counts](RESULTS.md#image-token-accounting) against fresh and cached input together.

Video requires [FFmpeg headers at build time](BUILD.md#optional-video-support)
and a decoder for the clip at runtime. Chat Completions samples frames and
ignores audio. Nano receives timestamped stills. The tests used CPU
preprocessing. Python cache settings do not control the Rust image cache.

## Memory and startup

- **Context limits apply per request.** Flash-Next allows 524,288 tokens.
  The official Nano checkpoint allows 1,048,576. Concurrent requests share
  the GPU pool. Reserving extra recurrent state slots reduces the space
  available for KV. Check the capacity reported at startup.
- **Allow room for the model and the cache.** The tested Flash-Next FP8
  embedding table alone occupies 47.68 GiB of host RAM. Its default HiCache
  budget adds 32 GB per rank. Nano defaults to 48 GB at TP1 or 32 GB total
  at TP2. Nano 3.5.0 doubled the requested TP2 budget. Both recipes reserve host Mamba state within the HiCache budget.
  [Sizing examples](docs/architecture/MEMORY-AND-PERSISTENCE.md#planning-a-single-gpu-installation)
- **Both recipes require the Rust HTTP server and Rust cache tree.**
  The Rust tree rejects a buffer-only host cache. The offline engine
  interface cannot start the Rust frontend.
- **Packed expert scales require one GPU.** Two-GPU FR-Spec uses the model’s
  default scales. The packed backend cannot use CPU weight offload, CUDA IPC
  weight caching or live weight updates.
  [Backend choices](CONFIGURATION.md#flash-next-fr-spec-settings)
- **A first launch does extra work.** Kernel compilation, graph capture and
  packing the expert scales can delay the first reply. New input shapes
  may still trigger compilation later. Keep your [startup cache](CONFIGURATION.md#startup-caching)
  writable across restarts.
- **NVMe PLE** requires the matching reader and an immutable local snapshot.
  Invalid snapshots stop startup. If PLE and NIXL share a drive, they compete
  for I/O. The 3.3.0 startup checks used RAM-backed PLE.
  [SSD setup and earlier measurements](docs/configuration/NVME-PLE.md)

## HiCache/NIXL

The client still needs to send conversation history. Penny can skip processing
the matching prefix while its complete state is available. A cache miss,
eviction, incomplete state or changed [namespace](docs/architecture/MEMORY-AND-PERSISTENCE.md#representation-namespaces)
can require recomputation. Keep an independent copy of any conversation you
need to retain.

Flash-Next enables NIXL FILE by default. On Nano, supply `--nixl on` and
`--nixl-storage-base DIR` for disk reuse. In the [3.5.0 restart checks](RESULTS.md#disk-restore-and-branching),
Flash-Next restored 63,872 tokens and Nano restored 63,808. Both answered
the edited question and then recovered the original answer.

For 3.3, the December 18 run at `50338b41558` retrieved all three keys in
**489,921 tokens**, and a separate fresh-process check at `7e32f9f4b5f`
restored **31,936 of a 31,940-token prompt** through NIXL FILE with all keys.
The December 11 3.2.2 checks at `0e1ce6eadcf` recorded the same pair, as
[earlier results](RESULTS.md#penny-royal-322) show. The focused December 18
run and the December 19 container check each disabled NIXL explicitly.

The experimental Flash-Next NVFP4 KV cache is off and unqualified. It takes an explicit
`--kv-cache-dtype nvfp4` with `SGLANG_QSA_NVFP4_KV=1`, runs only on SM120
with the FlashInfer attention paths and a native draft that inherits the KV
format, keeps the host tier in RAM only without the disk tier, and has no
configurator selector. No measurement in this guide covers it.

[Issue #217](https://github.com/jpezzulli/pennyroyal/issues/217)
tracks a TP2 report of short or missing disk writes when the host Mamba
pool filled on 3.1.7 and 3.2.0. On the same host, a
[3.2.1 follow-up](https://github.com/jpezzulli/pennyroyal/issues/217#issuecomment-7590338593)
restored 24,064 tokens after a full-pool write. The problem recurred on
[3.3.0 with 16 host slots and 48 GPU slots](https://github.com/jpezzulli/pennyroyal/issues/217#issuecomment-7878831356).
On 3.3.1 the reporter restored 24,064 tokens after increasing host capacity
to 87 slots per rank. See [host Mamba sizing and restart checks](docs/architecture/MEMORY-AND-PERSISTENCE.md#host-mamba-slots)
for the workaround. These runs do not establish a minimum slot count.

Filesystem watermarks include other data on the drive. The optional NIXL
byte budget applies to the active namespace and can be exceeded between
cleanup passes. [Disk cleanup](docs/architecture/MEMORY-AND-PERSISTENCE.md#disk-cleanup)

## Reasoning, tools, and vision

The [validation suite](https://github.com/jpezzulli/pennyroyal-validation)
measures the named checkpoint, settings and prompts. It does not establish
how much quality changes relative to the original higher-precision model or
unmodified upstream SGLang. Lossless reconstruction of expert scale bytes
answers a narrower question about how Penny stores the loaded model.

Flash-Next passed 25 of 30 automatic tool checks. Nano passed 26 of 30
with the coding map. Both made 29 exact selections with arguments.
The [tool results](QUALIFICATION_3.5.0.md#tools) cover wording misses
and the retry that hit the generation limit on the earlier Nano run.

In the [3.3 reasoning suite](RESULTS.md#qualification-by-revision), one
sequential answer contained a pseudocode error that capped the score at
35/100. All 30 tool selections and arguments were correct. Three final
answers missed the scorer’s exact wording.
For your own tools, inspect the selected function and its arguments as well
as the final answer. A parseable call can still request the wrong operation.

### Repeated prompts and quoted markers

On 3.0.2, a user [reported different next-token log probabilities](https://github.com/jpezzulli/pennyroyal/issues/84)
when repeating the same long prompt. The 3.2 replay did not isolate the cause.

Chat can distinguish a [quoted vision marker](https://github.com/jpezzulli/pennyroyal/pull/280)
from an attached image. Strict thinking filters tool-call markers in generated
reasoning. It leaves quoted text in prompts unchanged.

### 3.1.4 compatibility scope

Custom-tool grammar descriptions guide the model’s input to a tool. Penny
does not enforce those descriptions through constrained decoding. The
[Responses API checks](releases/3.1.4/README.md) did not qualify native tool
search, complete subagent workflows, asynchronous Guardian or remote
compaction.

## Performance interpretation

Use the native **mean** to compare sustained generation. A sampled peak is
the highest eligible reporting interval. At more than one request the rate is
the aggregate across the full batch. Client time to first token, cold prefill,
restored tokens and time spent running tools measure different parts of a
request. [Measurement method](RESULTS.md#how-we-measure-current-penny-performance)

Speculative decoding depends on how many proposals the target accepts. The
language, task, prompt history and sampling settings all affect that rate.
Compare the [same workload](RESULTS.md#packed-expert-scales) before attributing
a change to a particular optimization.

## Reproducibility

The [native build](BUILD.md) and [prebuilt image](docker/pennyroyal/README.md)
need a compatible driver and separately downloaded model files. The [release record](release-3.5.0.json) distinguishes the native baseline from image verification.

For a repeatable setup, record your checkpoint revision, launch settings,
GPU configuration and the source commit or image digest.

## Earlier release evidence

The [archived limitations page](https://github.com/jpezzulli/pennyroyal/blob/pennyroyal-v3.2.2/LIMITATIONS.md)
retains the full test conditions and exceptions for earlier releases.

### v2.5.0 scope

#### Online FP8

The [original measurements](docs/configuration/FP8.md) used an older KV pool and short test
windows. They do not predict current GPU headroom or output quality.

#### NVMe PLE

[Earlier SSD measurements](docs/configuration/NVME-PLE.md) covered a local drive and one GPU.
The RAM and SSD runs had different cache and compilation histories.

#### Startup and media controls

The v2.5.0 image tests used an 824,384-token pool. The separate million-token
test used CPU media preprocessing. [Historical results](RESULTS.md#explicit-1000000-token-capacity-option)

### v2.4.1 scope

The focused PLE kernel result did not establish an end-to-end decode gain.

### v2.4.0 scope

The prefill comparison used server timing on one cold prompt per length.
Earlier client timings include other work. That release did not compare
general model quality or sampled output parity.

### v2.3.1 maintenance scope

The maintenance regressions reproduced a GDN rounding defect on GPU. The
original live failure was not reproduced. [Changes](CHANGES.md#v231--gdn-rounding-maintenance)

### v2.3 validation scope

The [original FR-Spec report](https://github.com/jpezzulli/pennyroyal-validation/blob/main/results/qwen38-flash-next-frspec-20260905.md)
covers the early single-GPU comparison and its scoring and collection limits.
The experiment did not measure bit-for-bit sampled-output parity.

### Early Flash-Next integration

The original sparse-prefill correction covered unit-scale FP8 cache data.
The broader calibrated-scale proposal in
[upstream #36644](https://github.com/sgl-project/sglang/pull/36644) closed
without merging. [Backend guide](docs/architecture/BACKENDS.md)
