# Penny Royal release checklist

Use this checklist on the release's existing GitHub Project item. Mark each
item complete with a short result or link. Identify reused checks by source
and date; discuss exceptions rather than silently skipping them. This is a
maintainer checklist, separate from the public release announcement.

An explicitly accepted reuse or exception satisfies the relevant item when
its scope and date are recorded. This checklist does not reopen completed
qualification or reverse John's decision to reuse the 27B checks for 3.0.

For documentation-only corrections, open a PR against the published main
branch. After independent QA and verified integration, carry the applicable
edits to `dev`. This keeps the live guides current without shipping development
code or cutting another release.

## Prepare the release documentation

- [ ] Create `releases/<version>/` using the full version, for example
  `releases/3.5.3/`. Put the release notes in `README.md`, the package
  record in `release.json`, the qualification report in `qualification.md`
  and its data in `qualification.json`. Link the four files to each other.
- [ ] Add the version to the [release index](releases/README.md), newest
  first. Update the [change history](CHANGES.md), [results](RESULTS.md),
  [README](README.md) and [assistant guide](llms.txt) for the new release.
  Resolve guide and report links from the containing document, including
  JSON links. Keep build input paths relative to the source checkout at
  the recorded revision.
- [ ] Pin links in the published announcement to the release tag or verified
  commit. Verify older public links before retiring any original path.

## Stamp the release candidate

- [ ] Cut `release/<version>` from the agreed `dev` commit. On that branch
  only, replace `DEV` in `configs/pennyroyal/pennyroyal.version` with the
  three-part version (no `v` prefix). Align the configurator, launcher,
  Compose and environment image defaults and the `RELEASED_IMAGE` test pin.
  Commit the stamp before qualification and record the candidate SHA.
- [ ] From the candidate checkout, set `RELEASE_REF` to the intended tag
  (for example, `pennyroyal-v3.5.0`) and run this Bash check before building.
  It must reject an unstamped candidate even on detached HEAD.

```bash
[[ "$RELEASE_REF" =~ ^pennyroyal-v[1-9][0-9]*\.[0-9]+\.[0-9]+$ ]] &&
  test "$(cat configs/pennyroyal/pennyroyal.version)" = "${RELEASE_REF#pennyroyal-v}" &&
  python3 -m unittest scripts.pennyroyal.test_penny_recipes.ContainerDefaultsTest
```

- [ ] When carrying fixes back to `dev`, keep its version file at `DEV`.
  After publication, update the image defaults and stable release links
  on both branches. Verify that a native development checkout still prints
  `Penny Royal DEV` with its source SHA.

## Validation

Penny Royal 3.5 ships Flash-Next ModelOpt NVFP4 and LeChonk Nano MXFP4.
Check both profiles. Record the checkpoint, draft map, GPU count and
settings used. Separate CPU launch checks from hardware results.

- [ ] Complete the reasoning, tool, long-context and media suites for each maintained profile.
- [ ] Run the actual Codex client against `/v1/responses`. Verify a streamed reply, a follow-up and a harmless tool call whose result the answer uses. Resume a test conversation with prior tool output and replay a sanitized history containing standalone page context.
- [ ] Run Claude Code against the Anthropic `/v1/messages` API. Verify a streamed reply, a follow-up and a tool result used in the answer with thinking enabled. Check `/v1/messages/count_tokens` against reported input usage for the same image prompt, including cached input.
- [ ] Verify Pi used a tool result in a successful Penny Executor task. Record the task ID and serving revision. Run a separate Pi check only if that evidence is missing or the Pi path has changed since the task ran.
- [ ] In Open WebUI, verify a streamed reply through `/v1/chat/completions` and a follow-up that depends on the previous turn.
- [ ] Record each client's version, tested server revision, outcome and any gaps on the release item. Use disposable conversations for dedicated tests. Keep credentials and private histories out of the evidence. Direct API probes supplement the client runs.
- [ ] Record prefill, decode and time to first token for each profile.
- [ ] Check correct answers and actual cache reuse after restores on each profile.
- [ ] Check the changed behavior. Link dated evidence for unchanged paths.
- [ ] New fixes have focused regression checks and completed review.
- [ ] Results identify the tested source, model and settings. Reused results remain dated; failures are resolved or explicitly discussed.

## Setup and packaging

- [ ] Beta configurator updated for every accepted user-facing change, including defaults, supported combinations and generated startup settings. Record the checked revision on the release item.
- [ ] Every new user setting appears where needed: native instructions, host container startup files, environment examples and configurator.
- [ ] Verify the configurator saves, reloads and passes settings to the launched process. Identify which models it supports and check the direct commands for the others.
- [ ] Defaults agree across native, container and generated launches. For Flash-Next, check strict thinking on TP1 and TP2 with every width policy and supported scale backend. TP1 defaults to fixed W4 and 7 requests with 36 Mamba slots. TP2 defaults to tiered and 4 requests with 24 slots. Verify explicit overrides and keep diagnostics off by default.
- [ ] Check both Nano launchers with fixed W4, explicit and omitted draft maps, and NIXL on and off. Check the two-device grant, Rust tree and 32 GB total on Nano TP2, and the 48 GB default on TP1.
- [ ] Check the RTX PRO 6000 Blackwell launch settings for TP1 and TP2. Record which GPU configurations ran, the actual image identity and its size. The image retains Ampere and Ada build targets. Rust Chat processes images on CPU.
- [ ] Fresh-install and upgrade instructions fetch the correct files, including setup updates made after a runtime release.
- [ ] Version references, image defaults and compatibility hashes are updated.
- [ ] Update the user-visible Penny Royal version for the release. Before publication, verify its actual output in both the native release environment and built candidate container; record the commands or endpoints and output on the release item. Identify any upstream SGLang package version separately.
- [ ] Capture the native dependency baseline before the expensive container build: from the actual qualified native release environment, record the interpreter path, source and date, the Python version, and every installed package version, direct and transitive, with exact build identifiers and immutable source identity for locally built packages. A post-build `pip freeze` alone does not satisfy this gate.
- [ ] Pin every shared runtime dependency to its qualified baseline version so the image build installs that version instead of freshly selecting from broad requirements. Deliberate upgrades are accepted and validated natively first, then refresh the baseline and pins before the release build.
- [ ] Identify native-only development tools and container-only build or platform packages separately, with exact versions for container additions, and do not install native-only development tools into the image. Separating them is not permission to silently waive runtime parity.
- [ ] Local diagnostics remain off in the published defaults and are not exposed as a public setup option.

## README and documentation

- [ ] Configuration reference completed after release scope and defaults are agreed: all supported settings and overrides, defaults and recommendations for each profile, where to set them, interactions, and restart/cache effects (see [CONFIGURATION.md](CONFIGURATION.md)). Record the checked revision on the release item.
- [ ] Update the [README](README.md#documentation), `llms.txt`, release notes, qualification report and companion JSON files together. Document how to migrate copied launchers and saved settings. Follow their links to the current setup and download instructions, including the native and Docker upgrade paths.
- [ ] Check [limitations](LIMITATIONS.md), [memory and persistence](docs/architecture/MEMORY-AND-PERSISTENCE.md), [backends](docs/architecture/BACKENDS.md) and affected specialist guides against the actual launchers. Check defaults, supported checkpoints, cache locations, units, and what a restart reuses.
- [ ] Separate [community reports](COMMUNITY-RESULTS.md) from [release measurements](RESULTS.md). Label the tested version, hardware, topology and settings. Keep prior measurements with their original conditions. Record the checked revision on the release item.
- [ ] Human-readable wording; no defensive qualification boilerplate. In public copy, call the model’s original FP8 expert scales “default scales” and the losslessly compressed representation “packed scales.”
- [ ] Search terms, descriptive headings and canonical links preserved.
- [ ] Show current results for each maintained profile and link earlier results as dated history.
- [ ] Penny Royal name, approved logo assets and light/dark presentation are consistent.
- [ ] Native SGLang mean/peak measurements follow `RESULTS.md`; client wall-time rates stay separately labelled.
- [ ] README, setup-guide links and section anchors checked.
- [ ] Release notes follow the agreed format: problem, technical fix, user effect, credits and update instructions.
- [ ] Named platform fixes, such as WSL2, are explicitly mentioned.

## Board, issues and pull requests

- [ ] Board matches what shipped, what remains and what was deferred.
- [ ] Review related issues for replies or closure, and carry out the agreed actions.
- [ ] Every release change has an associated PR. Before submission, each maintainer-submitted PR covers one functional item with its related tests and documentation; record any explicitly approved exception on the release item.
- [ ] Every included PR has a disposition: merged, incorporated with changes, or deferred.
- [ ] Accepted contributor work goes through its original PR wherever possible. Necessary corrections are made there before merge.
- [ ] Release acknowledgements name direct Penny Royal contributors and community interaction; source notices and upstream lineage stay in their existing records.
- [ ] Contributor authorship and credit are preserved. Any adaptation has an agreed explanation and disposition for the original PR.
- [ ] Issue replies link to the actual fix or release.

## Publication

For substantial changes to the loader, GPU build stack, dependencies or
Dockerfile, build the candidate locally from the exact source and recipe first.
Verify package parity and run generation and tool calls on each maintained
profile on the target hardware. Then build that source and recipe in GitHub
Actions and verify the hosted image and digest before publication. For minor
packaging changes, build and smoke-test the candidate image. Record any agreed
exception and its scope and date on the release item. Reuse accepted runtime
qualification and promote the verified digest without rebuilding.

- [ ] Compare the candidate image’s installed versions against the approved native inventory and pins. Missing, extra or mismatched runtime dependencies block publication. Document any differences confined to development, build or platform packages. Record the baseline identity, pin file revision and parity result on the release item.
- [ ] Verify the hosted image by digest on the target hardware. Record the source revision, registry digest, version banner and smoke results. For startup-cache changes check both first use and reuse on the same writable mount.
- [ ] Complete the documentation and configurator checks above. Obtain John’s approval for the final notes and publication.
- [ ] Merge the reviewed source through the original PRs. Compare the release tree with the verified image source and account for any differences before tagging.
- [ ] Use the [container workflow](.github/workflows/pennyroyal-container.yml) with `promote_digest` and `image_tag` to promote the verified digest. Check that the build step was skipped and the version tag resolves to that digest.
- [ ] Tag the approved source and publish the notes. Never move a published tag.
- [ ] Publishing a GitHub release also triggers the container workflow. If the verified image has already been promoted, cancel the duplicate release-triggered build for that tag and confirm the public digest again.
- [ ] Verify the public README, release body, image reference and versioned downloads.

## Close out the release

The Git tag identifies the release. Keep main and `dev`, plus work that is
active, deferred or still needs recovery. Record remaining exceptions and
their owners on the release item.

- [ ] Reconcile published main into `dev` through a reviewed PR. Compare
  the result with both parents. Retain later development changes, the
  `DEV` stamp and the native preview instructions. Check the release pins,
  build inputs, launcher labels and matching tests.
- [ ] Verify a native rollback path for the latest published tag before
  retiring the previous one. Check the source, interpreter, native modules,
  dependencies and operator settings. Protect that checkout, its environment
  and required files from cleanup until a newer rollback has been verified.
  Record which paths are still in use.
- [ ] Remove local release images after publication, including test builds
  and pulled copies. Match each local ID to its release evidence and check
  for dependent containers first. Preserve shared caches, published images
  and historical tags.
- [ ] Retire completed local branches, worktrees, temporary environments
  and build artifacts individually. Verify recovery from published history,
  check tracked, untracked and ignored files, and inspect live references
  and shared paths. Keep unique work and qualification evidence. Skip any
  target whose ownership or use is uncertain.

## Return to everyday use

Restore the agreed service after each authorized validation window.
Everyday Penny uses a verified `dev` checkout and the operator's chosen
profile. Publication alone never changes the installation or starts a service.

- [ ] Publish with stall diagnostics off — the public default — and keep any loaded local diagnostic profile as a separate operator preference (it may be on), not a public default and not baked into the published settings.
- [ ] When the operator does relaunch, confirm API readiness and the operator's chosen diagnostic state for that launch; a launcher flag alone is insufficient.
- [ ] Report publication/build status and any remaining work.
