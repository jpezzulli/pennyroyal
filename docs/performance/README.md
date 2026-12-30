# Penny Royal performance and qualification

[Penny Royal](../../README.md) · [Guides](../README.md)

Read the [3.5.4 verification report](../../releases/3.5.4/qualification.md) for cache recovery, prefill and capped decode. The full writing comparison and the 98K coding runs used 3.5.2. We ran each model separately on one 96 GB RTX PRO 6000 Blackwell.

| Question | Evidence |
| --- | --- |
| How fast is one coding session or a batch of 16? | [LeChonk at 98K](../../RESULTS.md#coding-at-98k) |
| How do the models compare on the same writing jobs? | [Long-form generation](../../RESULTS.md#long-form-writing) |
| How long does the first token take with a cold prompt? | [Cold prefix prefill](../../releases/3.5.2/qualification.md#cold-prefix-prefill) |
| Can I resume after a restart? | [Cache capacity and restore](../../RESULTS.md#kv-capacity-and-restore) |
| What does a million-token request look like? | [Nano retrieval and timing](../../QUALIFICATION_3.5.0.md#long-context) |
| What do other owners see? | [Community reports](../../COMMUNITY-RESULTS.md) |

[Measurement method](../../RESULTS.md#how-we-measure-current-penny-performance) · [Results by version](../../RESULTS.md) · [Release records and JSON](../../releases/README.md) · [Earlier test data](../../evidence/README.md)

## Reading the numbers

### One person or a team

For one interactive session, start with the single-request row and time to first token. For a busy server, the aggregate column adds up what every active request generates. Each mean weights complete intervals by their duration.

The [3.5.2 coding tests](../../releases/3.5.2/qualification.md#coding-at-98k) used two prompts. One single-request pass started cold and the other reused most of the prefix. The concurrent runs shared a prefix and reached their output caps. Nano defaults to eight active requests. We raised that limit for the [10 through 16 request extension](../../RESULTS.md#coding-at-98k). The client measured each stream after its first token.

### First response or returning conversation

The [cold prompt runs](../../releases/3.5.2/qualification.md#cold-prefix-prefill) include the time to process new input. For a follow-up, look at [recovery from host memory and disk](../../releases/3.5.2/qualification.md#cache-recovery). The [Flash-Next prefill investigation](../../RESULTS.md#flash-next-prefill-slowdown) also records a slowdown and the differences in disk settings between runs.

### Time to complete a task

In the [3.5.0 reasoning suite](../../QUALIFICATION_3.5.0.md#reasoning), Flash-Next generated tokens faster for a single request. Nano completed the same nine sequential turns in 558.8 seconds versus 836.3 seconds for Flash-Next. Its answers used fewer tokens. See the [scores and tool checks](../../RESULTS.md#reasoning-and-tools) alongside elapsed time.

For examples with real applications, see [25 turns in Pi and a ten-slide presentation in Open WebUI](../../RESULTS.md#decode-rates-native-nextn-mtp-tp1). The rates include reasoning and exclude prefill and time spent running tools.

<a id="validation-suite"></a>
<a id="scope-and-limitations"></a>
<a id="independent-tp2-fp8-validation"></a>

## Qualification

**3.5.4 tested conversation branches with the host cache full.** LeChonk resumed one follow-up from 192,384 tokens of history instead of 34,048. [See the matched inputs and timings](../../releases/3.5.4/qualification.md#when-the-host-cache-was-full). The [short writing runs](../../releases/3.5.4/qualification.md#prefill-and-decode) use a 3,072-token cap and Unbound for Nano.

**3.5.3 passed focused checks on native and [Docker](../../releases/3.5.3/qualification.md#hosted-image).** Both profiles started, streamed a correct answer and used a tool result on the next turn. Nano returned valid JSON in all 12 native cases and four container checks. It solved the counting task in all six runs with the budget omitted or set to 4,096. [Results and tight-budget cases](../../releases/3.5.3/qualification.md)

**3.5.2 passed focused native and local container checks.** On one RTX PRO 6000, both models recovered edited and original conversations from RAM and disk and honored per-request thinking budgets. Both ran from the [same local image](../../releases/3.5.2/qualification.md#container-verification), matched their native KV capacity and completed the dependent tool and image checks. CPU and Gloo checks covered two-rank behavior. [Timing tables and limits](../../releases/3.5.2/qualification.md) · [Package status](../../releases/3.5.2/release.json)

**3.5.1 passed focused native and container testing.** We ran both models on the [same hosted image](https://github.com/users/jpezzulli/packages/container/pennyroyal/1852092822) after checking the local build. [Boot and request times](../../releases/3.5.1/qualification.md#container-verification) Both profiles completed the dependent tool and vision checks. We tested cache recovery on one GPU and checked two-rank behavior with CPU and Gloo. [Full timing tables](../../releases/3.5.1/qualification.md) · [Package status](../../releases/3.5.1/release.json)

For 3.5.0 we ran **Codex, Claude Code, Open WebUI and Pi** against both models. Codex and Claude Code recalled a value after we deleted the file they had read. On one Nano request containing a JPEG from Claude Code, Penny counted 2,692 input tokens. On replay it reused 2,688 tokens and processed four new ones.

We restarted each server and replayed a long conversation. Flash-Next recovered **63,872 tokens** from disk and Nano recovered **63,808**. We changed a key halfway through the prompt, checked the new answer and asked for the original again. Both models got both answers right.

The [full qualification report](../../QUALIFICATION_3.5.0.md) covers the eight reasoning problems, tools, media, client versions, cache recovery, failures and reruns. [Download the structured results](../../qualification-3.5.0.json). We ran live client and cache checks on one GPU and checked two-rank startup and cache selection on CPU. [Two-GPU evidence and limits](../../RESULTS.md#configuration-coverage)

<details>
<summary>Earlier Flash-Next qualification</summary>

On 3.3.1 we sent **493,837 tokens and four images** in a single request. Penny recovered all three keys and all four slide titles in order. The two cold runs took 36.13 and 37.26 seconds to first token. Replaying the request reused 493,824 tokens and took 5.15 seconds to first token. [Client and image tests](../../RESULTS.md#penny-royal-331)

On 3.3.0, three long conversations with five images totaled **1.43 million input tokens**. Penny recovered all nine keys and five slide titles on both passes. The second pass reused 1,433,792 tokens from GPU memory.

The full 3.3 suite also covered reasoning, tools, vision, agent workflows and cache recovery from RAM and NVMe. [Results and exceptions by revision](../../RESULTS.md#qualification-by-revision) · [Earlier two-GPU field reports](../../COMMUNITY-RESULTS.md#flash-next-on-two-gpus)

</details>

Our [validation suite](https://github.com/jpezzulli/pennyroyal-validation)
contains the reasoning, tool, image, context, and performance tests.
