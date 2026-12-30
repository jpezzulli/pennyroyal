# Penny Royal 3.3.1

[All releases](../README.md) · [Release record](release.json)

**We don’t recommend using 3.3.0.** When we moved the API server to Rust, we missed some of the ways clients send conversation history, tools and images. Codex could fail on the first message. Claude Code could hit an error when a tool returned an image or a reference to another tool. [Upgrade to 3.3.1](#update).

## What changed

- **Codex** can reopen conversations containing page selections, attachments and earlier tool results. The Responses API accepts the metadata and reasoning options Codex sends. Client metadata stays out of the prompt and reply.
- **Claude Code** can use deferred tools, read images and resume a conversation with thinking enabled. Image token counts include cached input. When the client requests thinking updates, Penny keeps the reasoning private.
- **Chat Completions** again honors stop conditions, minimum output length, `min_p`, repetition penalty and reasoning controls. Tool examples inside Markdown fences stay literal. Changing `cache_salt` or `extra_key` keeps conversations in separate cache namespaces.
- **Images** can arrive inline or by HTTP or HTTPS URL. The server checks each redirect against the configured host list and honors `no_proxy` overrides, including IPv6 addresses. On `/generate`, it checks every request in a batch for too many images before starting any downloads. [Image settings](../../CONFIGURATION.md#image-urls)

## What we tested

We ran Codex, Claude Code, Open WebUI and Pi against the native server on one RTX PRO 6000. We reopened chats, ran tools and checked that the next answer used the result. A 493,837-token request with four images recovered all three keys and four slide titles. Its replay reused 493,824 tokens.

All 18 generation requests finished normally across one, four, six and seven concurrent requests. GPU cache capacity stayed at **1,513,408 tokens**. [Native results and scope](../../RESULTS.md#penny-royal-331)

We also tested the [container by digest](release.json). Codex streamed a reply, recalled it on the next turn and used the result of a shell command. The image passed the dependent tool and vision checks, including redirected image URLs across all three APIs.

## Update

- [Native](../../BUILD.md#update-an-existing-install) — from 3.3.0, rebuild the Rust HTTP module and restart. Keep your FlashInfer build, Rust cache tree and W4 sampler libraries.
- [Docker](../../docker/pennyroyal/README.md#start-and-verify) — switch to `ghcr.io/jpezzulli/sglang-rtxpro6000:v3.3.1` with your existing 3.3.0 settings.

In your Codex profile for Penny, set `web_search = "disabled"`. Penny supports client tools but cannot run OpenAI’s hosted search. [Codex and Claude Code settings](../../CONFIGURATION.md#codex-and-claude-code)

[Release record](release.json) · [3.3 feature release](../3.3.0/README.md)

<details>
<summary>Pull requests by area</summary>

- **Client compatibility** [#306](https://github.com/jpezzulli/pennyroyal/pull/306) · [#310](https://github.com/jpezzulli/pennyroyal/pull/310) · [#311](https://github.com/jpezzulli/pennyroyal/pull/311) · [#312](https://github.com/jpezzulli/pennyroyal/pull/312)
- **Chat generation, tools and history** [#313](https://github.com/jpezzulli/pennyroyal/pull/313) · [#314](https://github.com/jpezzulli/pennyroyal/pull/314) · [#315](https://github.com/jpezzulli/pennyroyal/pull/315) · [#316](https://github.com/jpezzulli/pennyroyal/pull/316) · [#317](https://github.com/jpezzulli/pennyroyal/pull/317) · [#318](https://github.com/jpezzulli/pennyroyal/pull/318) · [#319](https://github.com/jpezzulli/pennyroyal/pull/319) · [#320](https://github.com/jpezzulli/pennyroyal/pull/320) · [#321](https://github.com/jpezzulli/pennyroyal/pull/321)
- **Remote images** [#322](https://github.com/jpezzulli/pennyroyal/pull/322) · [#323](https://github.com/jpezzulli/pennyroyal/pull/323)
- **Packaging, guides and qualification** [#307](https://github.com/jpezzulli/pennyroyal/pull/307) · [#308](https://github.com/jpezzulli/pennyroyal/pull/308) · [#324](https://github.com/jpezzulli/pennyroyal/pull/324) · [#325](https://github.com/jpezzulli/pennyroyal/pull/325)

</details>
