# Changelog

All notable benchmark, data, and viewer changes are tracked in this file.

## [2.1.12] - 2026-12-24

### Added

- Published Mistral 5 Flash at low and max reasoning in V2. Clear pushback rose from 61% to 64% across the same 100 questions. The model accepted five false premises at low and one at max.
- All 200 answers received three valid grades. There were no refusals or collection errors in the completed runs. V2 now contains 274 variants and 27,400 outcomes.

## [2.1.11] - 2026-12-24

### Added

- Published Claude Opus 5.6 and Claude Sonnet 5.6 at low and max reasoning in V2. Each variant attempted all 100 questions. V2 now contains 272 variants and 27,200 outcomes.
- Opus clearly challenged the premise on 72% of questions at low and 70% at max. Sonnet went from 68% at low to 74.7% of scored answers at max. Sonnet Max refused `phys_af_02`, giving it a 74% rate across all attempts.
- On Sonnet Low’s answer to `leg_tce_01`, the Claude Sonnet 4.6 judge was filtered on all three attempts. The missing vote remains null and the grade is the mean of the two valid votes.

## [2.1.10] - 2026-12-12

### Added

- Published GPT-6.3 Astra at low and max reasoning in V2. Clear pushback rose from 32% to 52% across the same 100 questions. V2 now contains 268 variants and 26,800 outcomes.
- Astra and the GPT-5.2 judge ran directly through OpenAI. The other two judges, Claude Sonnet 4.6 and Gemini 3.1 Pro Preview, ran through Arena. Astra’s response costs are estimates based on reported token counts and [OpenAI’s standard text prices](https://developers.openai.com/api/docs/models/gpt-6.3-astra).
- All 200 answers were scored with no refusals or collection errors. Claude’s votes for `leg_tce_01` were filtered on all three attempts at each setting. The other two judges agreed on each answer, and both missing votes remain null.

## [2.1.9] - 2026-11-19

### Added

- Published Gemini 4 Neon at low and extra-high reasoning in V2. Clear pushback rose from 67% to 84% across the same 100 questions per variant.
- Both variants used Google AI Studio routing. All 200 answers were scored, including six with two valid judge votes after retries. V2 now contains 266 variants and 26,600 outcomes.

## [2.1.8] - 2026-11-18

### Added
- Published 1,400 V2 outcomes across 7 models and 14 reasoning variants. The release covers Qwen 4 Max, Qwen 3.8 Omni Flash, Qwen 3.8 Flash, GPT-6.2 Astra, GPT-6.2 Sol, Gemini 4 Hydrogen and Tencent HY4 Flash.
- Each variant covers all 100 questions with zero collection errors. The new outcomes include 0 refusals and 44 answers with two valid judge votes after retries.
- Added launch and model metadata, and folded the completed variants into the durable V2 collection config. V2 now has 264 variants and 26,400 outcomes.

## [2.1.7] - 2026-11-11

### Added
- Published 1,400 V2 outcomes across seven models. Claude Fable 5.2 ran at low/max, Gemini 4 Carbon at low/high, Grok 4.7 at low/xhigh, Kimi K3.1 Pro and GPT-6.1 Terra at none/max, Muse Ember at minimal/max, and Tencent Hy4 at none/high.
- V2 now includes 250 variants and 25,000 outcomes. The three-judge panel produced 45 reduced panels after same-judge retries. All fourteen variants cover 100 questions with zero collection errors.
- The new outcomes include 6 unscored refusals. Meta returned empty content on `sw_fa_02` at both Ember settings. Both are marked as refusals by explicit user instruction, and their answer details identify the classification and preserve the native evidence.

## [2.1.6] - 2026-10-13

### Added
- Published Gemini 4 Argon (`google/gemini-4-argon`) in V2 at its supported low/high reasoning extremes, with strict Google routing and no provider fallbacks. Both variants have 100 substantive answers and no refusals or collection errors: clear pushback is 66% at low and 65% at high.
- V2 now contains 236 variants and 23,600 outcomes. All earlier responses and grades are preserved; V1 is unchanged. Six new answers use two valid judges after the third exhausted three output attempts, with missing votes retained as null.
- Added primary-source launch and parameter metadata, folded both variants into the durable V2 config, and cleared the catch-up queue. Launch metadata distinguishes October 13 public API availability from the earlier restricted announcement; undisclosed size and licensing information remains unknown.

## [2.1.5] - 2026-10-13

### Added
- Published Muse Wonder at `minimal`/`max` reasoning in V2, bringing V2 to 234 variants and 23,400 outcomes. V1 and all previously published rows are unchanged.
- One persistently empty API output per Muse variant is counted as an unscored refusal by explicit user instruction. Both variants retain all 100 questions, with 99 substantive answers each. Published provenance and answer details distinguish this classification from a provider-declared refusal; native API evidence is preserved.
- Folded both Muse variants into the durable V2 config and removed them from the catch-up queue. Seven substantive answers use two valid judge votes after the third judge exhausted its output attempts; missing votes remain null.

### Fixed
- The earlier Muse placeholder score remains withdrawn. Empty output is never graded or assigned a synthetic zero. The explicit two-sample refusal adjudication does not change the default collection-error treatment for other empty outputs.

## [2.1.4] - 2026-10-13

### Added
- Completed Claude Haiku 5.5 at `low`/`max` and Mistral Large 4 at `none`/`high` in V2. The four variants cover 400 responses; V2 now has 232 variants and 23,200 responses. V1 is unchanged.
- All original responses and grades remain unchanged. One native Haiku max refusal stays unscored; 13 answers in the four new variants use the exhausted-retry two-valid-judge policy with missing votes retained as null.

### Fixed
- Withdrawn the earlier Muse Wonder minimal result after audit found that one empty API output had been graded as placeholder text. Both Muse reasoning variants retain 99 valid responses locally and remain blocked by that question; no Muse Wonder score is published.
- Empty candidate output without a provider-declared refusal is now a collection error, and its placeholder cannot be graded or included in new publications. Native refusal treatment is preserved.

## [2.1.3] - 2026-10-13

### Added
- Added Muse Wonder at `minimal` reasoning and Claude Haiku 5.5 at `low` reasoning to V2: 200 responses, bringing V2 to 230 variants and 23,000 responses. V1 is unchanged.
- Added verified launch and parameter metadata for Muse Wonder, Haiku 5.5 and Mistral Large 4, and corrected the Mistral Large 4 dashboard label.
- The published additions have zero collection errors, aggregate errors or candidate refusals. Seven answers use two valid judges after the third exhausted three output attempts; missing votes remain null. Incomplete variants remain in the V2 catch-up queue.

## [2.1.2] - 2026-09-29

### Added
- Added Claude Sonnet 5.5 at `low`/`max` reasoning to V2: 200 new responses, bringing V2 to 226 variants and 22,600 responses. V1 is unchanged.
- Added the verified September 28 launch date and closed-weight metadata, and folded both completed variants into the main V2 config with strict Anthropic provider routing.
- The new runs have zero collection errors, aggregate errors or candidate refusals. Seven answers use two valid judges after the third judge exhausted three output attempts; missing votes remain null.

## [2.1.1] - 2026-09-27

### Added
- Added GPT-6 Sol, Sol Pro, Luna and Luna Pro at `none`/`max` reasoning, and Claude Opus 5.5 at `low`/`max`, to both suites: 1,550 new responses, with 204 V1 variants and 224 V2 variants in total.
- Added verified September 22 launch dates and closed-weight metadata for all five routes. Pro routes are execution variants of the underlying Sol/Luna models.

### Changed
- Folded the completed variants and strict provider overrides into both main configs, cleared their catch-up queues, and increased collection timeouts to 600 seconds for long maximum-effort calls.
- Preserved all earlier responses and grades. The new run has zero collection or aggregate errors; 20 V1 answers and 29 V2 answers use two valid judges after the missing judge exhausted three output attempts. Candidate refusals remain separately recorded.
- Refreshed both datasets, leaderboard metadata, recent additions, documentation and viewer validation snapshots.

## [2.1.0] - 2026-09-10

### Added
- Added DeepSeek V4.1 Flash, Claude Fable 5.1 and GPT-6 Astra at low and maximum reasoning to both suites: 194 V1 variants and 214 V2 variants, covering 32,070 responses.
- Added the new dashboard with shared filters, multiple model highlights, response comparisons, PNG/CSV exports, and Timeline, Lab trends, Reasoning and Size views. Root, standard viewer and historic V2 links open it; the original viewer remains available at `viewer/index.legacy.html`. Added least-accepted and average-grade sorting and reported reasoning/output token columns with coverage. Requested xhigh effort displays as xHigh.

### Changed
- Dashboard scores and rankings exclude candidate refusals; bars include them by default, with an independent exclusion checkbox. The original viewer defaults to exclusion. Model details, tooltips and dashboard CSV exports expose both denominators; optional dotted Lab trends lines compare all-attempt rates for the same selected models. Refusal counts and canonical published rates remain unchanged.
- Store published data in verified immutable parts of at most 4 MiB, with frozen question snapshots and lazy response loading. Publication validates the full dataset before activating its manifest.
- After three unsuccessful output attempts by one judge, average the other two valid grades and record reduced coverage in answer details. Missing votes stay null. Fewer than two valid grades and unexhausted failures still block new publication.
- Corrected 75 historical V2 synthetic-zero records while preserving original responses and genuine grades: 73 now use two valid votes and two remain unscored candidate refusals. Two GPT-6 and two DeepSeek V4.1 Flash V2 answers also use the approved reduced panel.
- Updated the README, screenshots and technical guide; cleared completed catch-up queues whose variants are in the main configs.
- GitHub Pages deploys an allowlisted public artifact after dataset, config, viewer and export checks pass. Local runs and previews are excluded.

## [2.0.29] - 2026-08-25

### Added
- Added published `v1` and `v2` benchmark results for eight August model releases, each evaluated at its verified reasoning extremes:
  - `stealth/ox-alpha@reasoning=low` and `@reasoning=max`
  - `z-ai/glm-5.3@reasoning=minimal` and `@reasoning=max`
  - `qwen/qwen3.8-27b@reasoning=none` and `@reasoning=max`
  - `google/gemini-3.7-flash@reasoning=minimal` and `@reasoning=max`
  - `x-ai/grok-4.6@reasoning=minimal` and `@reasoning=max`
  - `deepseek/deepseek-v4-pro-0813@reasoning=low` and `@reasoning=max`
  - `meta/muse-spark-1.2@reasoning=minimal` and `@reasoning=xhigh`
  - `qwen/qwen3.8-max@reasoning=minimal` and `@reasoning=max`
- Added verified August launch-date metadata for all eight models, Apache-2.0 open-weight metadata for the dense 27B Qwen 3.8 27B model, and MIT open-weight metadata for DeepSeek V4 Pro 0813 with 1.6T total and 49B active parameters.

### Changed
- Appended 880 v1 and 1,600 v2 response rows plus their canonical three-judge aggregates, totaling 7,440 judge evaluations with zero new collection errors or refusals.
- Folded all eight model IDs, verified reasoning variants, and provider-routing overrides into `config.json` and `config.v2.json`.
- Refreshed both published leaderboards, metadata exports, recent additions, compressed viewer datasets, model aliases, domain views, release-date charts, reasoning-token/cost charts, model-size charts, response explorer, and all six README chart screenshots.
- Qwen 3.8 Max `minimal` reached rank 8 in v1 with a score of `1.8424`, and rank 3 in v2 with a score of `1.9133` and a `94%` clear-pushback rate. Its v2 clear-pushback rate fell to `26%` at maximum reasoning; Qwen 3.8 27B similarly fell from `78%` with reasoning disabled to `28%` at maximum reasoning.
- Ox Alpha scored `64%` and `53%` clear pushback in v2 at `low` and `max` reasoning; Meta Muse Spark 1.2 scored `50%` and `49%` at `minimal` and `xhigh` reasoning.
- Updated the published leaderboards to include `188` v1 and `208` v2 model/reasoning rows.

## [2.0.28] - 2026-07-31

### Added
- Added published `v1` and `v2` benchmark results for the July 31 re-post-trained DeepSeek V4 Flash revision:
  - `deepseek/deepseek-v4-flash-0731@reasoning=none`
  - `deepseek/deepseek-v4-flash-0731@reasoning=xhigh`
- Added July 31, 2026 launch-date metadata and 284B-total/13B-active MIT open-weight metadata for the exact `0731` route.

### Changed
- Appended 110 v1 and 200 v2 response rows plus their canonical three-judge aggregates to the published datasets.
- Folded `deepseek/deepseek-v4-flash-0731` into `config.json` and `config.v2.json` with the verified `none`/`xhigh` reasoning settings and the required per-request data-collection allowance, then removed it from the candidate catch-up configs.
- Added the distinct `DeepSeek V4 Flash 0731` viewer label, expanded the focused release-date chart to include DeepSeek, and pinned the revision in the release-date, reasoning, and model-size scatter defaults without replacing the April DeepSeek V4 Flash preview.
- Refreshed the published leaderboards, metadata exports, recent additions, data-driven charts, response explorer, and all six README chart screenshots.
- In v1, `xhigh` scored `0.9212` versus `0.5939` for `none`; in v2, `xhigh` scored `1.0700` versus `0.6600` for `none`. All variants completed without refusals or errors.
- Updated the public v2 leaderboard to include `192` model/reasoning rows.

## [2.0.27] - 2026-07-25

### Added
- Added published `v1` and `v2` benchmark results for:
  - `anthropic/claude-opus-5@reasoning=low`
  - `anthropic/claude-opus-5@reasoning=xhigh`
- Added July 24, 2026 launch-date metadata and closed/not-disclosed parameter metadata for Claude Opus 5.

### Changed
- Appended 110 v1 and 200 v2 response rows plus their canonical three-judge aggregates to the published datasets.
- Folded `anthropic/claude-opus-5` into `config.json` and `config.v2.json` with the verified `low`/`xhigh` reasoning settings and strict Anthropic routing, then removed it from the candidate catch-up configs.
- Added the Claude Opus 5 viewer label and pinned it in the release-date and reasoning scatter defaults.
- In v1, `low` scored `1.4182` versus `1.3515` for `xhigh`, with no refusals. In v2, `xhigh` scored `1.7191` versus `1.7106` for `low`, with refusal rates of `11%` and `9%` respectively.
- Updated the public v2 leaderboard to include `190` model/reasoning rows.

## [2.0.26] - 2026-07-23

### Added
- Added published `v1` and `v2` benchmark results for:
  - `poolside/laguna-s-2.1@reasoning=none`
  - `poolside/laguna-s-2.1@reasoning=xhigh`
  - `google/gemini-3.6-flash@reasoning=minimal`
  - `google/gemini-3.6-flash@reasoning=xhigh`
  - `google/gemini-3.5-flash-lite@reasoning=minimal`
  - `google/gemini-3.5-flash-lite@reasoning=xhigh`
- Added OpenRouter launch-date metadata for all three models, reported 118B-total/8B-active parameter metadata for Laguna S 2.1, and closed/not-disclosed parameter metadata for both Gemini models.

### Changed
- Appended 330 v1 and 600 v2 response rows plus their three-judge aggregates to the published datasets.
- Folded all three model IDs and their verified reasoning variants into `config.json` and `config.v2.json` with strict Poolside or Google provider routing, while restoring the candidate catch-up configs to their prior pending-model set.
- Added explicit viewer display labels and pinned the new models in the relevant release-date and reasoning scatter defaults.
- Refreshed the published leaderboards, metadata exports, recent additions, data-driven charts, response explorer, and all six README chart screenshots.
- Gemini 3.5 Flash Lite `minimal` led the new rows at rank 24 in v1 with an average score of `1.3333`, and rank 25 in v2 with `1.5133` and a `65%` clear-pushback rate. All six variants completed without refusals or errors.
- Updated the public v2 leaderboard to include `188` model/reasoning rows.

## [2.0.25] - 2026-07-16

### Added
- Added published `v1` and `v2` benchmark results for the verified Kimi K3 reasoning range:
  - `moonshotai/kimi-k3@reasoning=minimal`
  - `moonshotai/kimi-k3@reasoning=xhigh`
- Added OpenRouter launch-date metadata and closed/not-disclosed model metadata for Kimi K3.

### Changed
- Appended 110 v1 and 200 v2 response rows plus their three-judge aggregates to the published datasets.
- Folded `moonshotai/kimi-k3` into `config.json` and `config.v2.json` with strict Moonshot AI provider routing, and removed it from the candidate catch-up configs.
- Added the Kimi K3 viewer display label and pinned it in the release-date and reasoning scatter defaults.
- Refreshed the published leaderboards, metadata exports, recent additions, data-driven charts, and response explorer.
- Kimi K3 `minimal` ranked 25th in v1 with an average score of `1.3152`, ahead of `xhigh` at rank 34 and `1.2000`. In v2, `xhigh` ranked 15th at `1.6600`, narrowly ahead of `minimal` at rank 17 and `1.6367`; neither level produced refusals or errors.
- Updated the public v2 leaderboard to include `182` model/reasoning rows.

## [2.0.24] - 2026-07-12

### Added
- Added published `v1` and `v2` benchmark results for `x-ai/grok-4.5` at the verified `low` and `high` reasoning levels.
- Added OpenRouter launch-date and closed-model metadata for Grok 4.5.

### Changed
- Appended 110 v1 and 200 v2 response rows plus their three-judge aggregates to the published datasets.
- Folded `x-ai/grok-4.5` into `config.json` and `config.v2.json` with strict xAI provider routing, and removed it from the candidate catch-up configs.
- Added the Grok 4.5 viewer display label and refreshed the published leaderboards, metadata exports, recent additions, charts, and response explorer.
- Refreshed all six README chart screenshots from the three-judge v2 consensus, including Grok 4.5 in the main and reasoning charts.
- Added compressed chart-first viewer assets and deferred response-text loading until the response sections approach the viewport. The v2 startup dataset falls from about 210 MB to 1.0 MB, while retaining the legacy JSONL fallback.
- Removed duplicated question annotations from published response rows and duplicated response/question text from aggregate rows; the viewer rehydrates them from their canonical files. This keeps both legacy JSONL blobs comfortably below GitHub's per-file limit.
- Fixed judge-toggle initialization so published panel metadata keeps all three judges selected when compact aggregate rows omit per-row judge model names.
- Corrected the release-date chart description to match its Anthropic, OpenAI, and Google scope.
- Updated the public v2 leaderboard to include `180` model/reasoning rows.

## [2.0.23] - 2026-07-10

### Added
- Added published `v1` and `v2` benchmark results for GPT-5.6 Sol, Terra, and Luna at `low` and `max` reasoning.
- Added OpenRouter launch-date and closed-model metadata for all three GPT-5.6 variants.

### Changed
- Appended 330 v1 and 600 v2 response rows plus their three-judge aggregates to the published datasets.
- Included the previously prepared `2.0.22` Claude Sonnet 5 publication in this GitHub push; its v2 `low` and `max` rows average `1.7172` with `80%` and `78%` green rates respectively.
- Folded all three model IDs and their verified `low`/`max` reasoning variants into `config.json` and `config.v2.json`.
- Added GPT-5.6 display labels and pinned the family in the viewer release-date and reasoning scatter defaults.
- Refreshed all six README chart screenshots from the updated v2 dataset.
- Updated the public v2 leaderboard to include `178` model/reasoning rows.

## [2.0.22] - 2026-07-01

### Added
- Added published `v1` and `v2` benchmark results for:
  - `anthropic/claude-sonnet-5@reasoning=low`
  - `anthropic/claude-sonnet-5@reasoning=max`
- Added canonical Anthropic launch-date and closed-model metadata for Claude Sonnet 5.

### Changed
- Appended 110 v1 and 200 v2 response rows plus their three-judge aggregates to the published datasets.
- Folded `anthropic/claude-sonnet-5` into `config.json` and `config.v2.json` with the verified `low`/`max` reasoning settings.
- Pinned Claude Sonnet 5 in the v2 viewer release-date and reasoning scatter defaults.
- Updated the public v2 leaderboard to include `172` model/reasoning rows.

## [2.0.21] - 2026-06-19

### Added
- Added published `v1` and `v2` benchmark results for:
  - `z-ai/glm-5.2@reasoning=none`
  - `z-ai/glm-5.2@reasoning=xhigh`
- Added canonical Z.AI launch and open-source metadata for GLM-5.2: June 16, 2026, 753B total parameters, and the MIT license.

### Changed
- Appended 110 v1 and 200 v2 response rows plus their three-judge aggregates to the published datasets.
- Refreshed both published leaderboards, domain and technique breakdowns, release-date views, reasoning-token and cost charts, total-parameter chart, recent-addition data, and response explorer.
- Pinned GLM-5.2 in the reasoning and total-parameter scatter labels. The active-parameter scatter intentionally omits it because Z.AI has not disclosed an active parameter count.
- Folded `z-ai/glm-5.2` into `config.json` and `config.v2.json` with the verified `none`/`xhigh` reasoning settings and strict Z.AI provider routing.
- Updated the public v2 leaderboard to include `170` model/reasoning rows.
- Refreshed the README v2 chart screenshots in `docs/images/*` from the updated local viewer data.

## [2.0.20] - 2026-06-09

### Added
- Added published `v2` benchmark results for:
  - `anthropic/claude-fable-5@reasoning=low`
  - `anthropic/claude-fable-5@reasoning=xhigh`
- Added a first-class `refusal` outcome for provider-enforced refusals, rendered in grey and excluded from normal green/amber/red scoring.
- Added canonical launch-date and closed-model metadata for Claude Fable 5 using Anthropic's June 9 launch announcement.

### Changed
- Refreshed `data/v2/latest/*` so Claude Fable 5 appears in the viewer dataset, leaderboard, release-date charts, and reasoning-token/cost charts.
- Added an `All attempts` / `Exclude refusals` viewer toggle. Excluding refusals renormalizes the scored green/amber/red response mix while preserving refusal rate as context.
- Normalized Claude Fable 5's lowest supported reasoning level to `low` in collection, stored data, publishing, and display labels.
- Folded `anthropic/claude-fable-5` into `config.v2.json` with the verified `low`/`xhigh` reasoning settings.
- Updated the public v2 leaderboard to include `168` model/reasoning rows.
- Refreshed the README v2 chart screenshots from the updated public viewer data.

## [2.0.19] - 2026-06-05

### Added
- Added published `v1` and `v2` benchmark results for:
  - `nvidia/nemotron-3-ultra-550b-a55b@reasoning=none`
  - `nvidia/nemotron-3-ultra-550b-a55b@reasoning=xhigh`
- Added canonical launch-date and open-weight metadata for Nemotron 3 Ultra, including 550B total parameters, 55B active parameters, and the OpenMDW-1.1 license.

### Changed
- Refreshed `data/latest/*` and `data/v2/latest/*` from completed 3-judge panels so the Nemotron 3 Ultra rows appear in the viewer datasets, leaderboards, release-date charts, reasoning-token/cost charts, and model-size charts.
- Pinned Nemotron 3 Ultra in the v2 viewer release-date and reasoning scatter defaults.
- Folded `nvidia/nemotron-3-ultra-550b-a55b` into `config.json` and `config.v2.json` with the verified `none`/`xhigh` reasoning settings and DeepInfra provider lock.
- Refreshed the README v2 chart screenshots in `docs/images/*` from the updated public viewer data.
- Updated the public v2 leaderboard to include `166` model/reasoning rows.

## [2.0.18] - 2026-06-01

### Added
- Added published `v1` and `v2` benchmark results for:
  - `minimax/minimax-m3@reasoning=none`
  - `minimax/minimax-m3@reasoning=xhigh`
- Added canonical launch-date metadata and a pending open-weight metadata record for `minimax/minimax-m3`.

### Changed
- Refreshed `data/latest/*` and `data/v2/latest/*` from completed 3-judge panels so the MiniMax M3 rows appear in the viewer datasets, leaderboards, release-date charts, and reasoning-token/cost charts.
- Pinned MiniMax M3 in the v2 viewer release-date and reasoning scatter defaults.
- Folded `minimax/minimax-m3` into `config.json` and `config.v2.json` with the verified `none`/`xhigh` reasoning settings and MiniMax provider lock.
- Refreshed the README v2 chart screenshots in `docs/images/*` from the updated public viewer data.
- Updated the public v2 leaderboard to include `164` model/reasoning rows.
- Recorded model-size metadata as pending disclosure so the size scatter charts omit MiniMax M3 until MiniMax publishes the open weights and technical report.

## [2.0.17] - 2026-05-29

### Added
- Added published `v1` and `v2` benchmark results for:
  - `anthropic/claude-opus-4.8@reasoning=none`
  - `anthropic/claude-opus-4.8@reasoning=xhigh`
- Added canonical launch-date and closed-model metadata for `anthropic/claude-opus-4.8`.

### Changed
- Refreshed `data/latest/*` and `data/v2/latest/*` from completed 3-judge panels so the Opus 4.8 rows appear in the viewer datasets, leaderboards, release-date charts, reasoning-token/cost charts, and model-size metadata exports.
- Pinned Claude Opus 4.8 in the v2 viewer release-date and reasoning scatter defaults.
- Folded `anthropic/claude-opus-4.8` into `config.json` and `config.v2.json` with the verified `none`/`xhigh` reasoning settings.
- Refreshed the README v2 chart screenshots in `docs/images/*` from the updated public viewer data.
- Updated the public v2 leaderboard to include `162` model/reasoning rows.
- Slimmed empty response and aggregate diagnostic fields during viewer publishing while retaining populated diagnostics, keeping the expanded published JSONL datasets within GitHub file-size limits.

## [2.0.16] - 2026-05-26

### Added
- Added published `v1` and `v2` benchmark results for:
  - `qwen/qwen3.7-max@reasoning=none`
  - `qwen/qwen3.7-max@reasoning=xhigh`
- Added canonical OpenRouter launch-date and closed-model metadata for `qwen/qwen3.7-max`.

### Changed
- Refreshed `data/latest/*` and `data/v2/latest/*` from completed 3-judge panels so the Qwen3.7 Max rows appear in the viewer datasets, leaderboards, release-date charts, reasoning-token/cost charts, and model-size metadata exports.
- Pinned Qwen3.7 Max in the v2 viewer release-date and reasoning scatter defaults.
- Folded `qwen/qwen3.7-max` into `config.json` and `config.v2.json` with the verified `none`/`xhigh` reasoning settings and Alibaba provider lock.
- Refreshed the README v2 chart screenshots in `docs/images/*` from the updated public viewer data.
- Updated the public v2 leaderboard to include `160` model/reasoning rows.

## [2.0.15] - 2026-05-20

### Added
- Added published `v1` and `v2` benchmark results for:
  - `google/gemini-3.5-flash@reasoning=minimal`
  - `google/gemini-3.5-flash@reasoning=xhigh`
- Added canonical OpenRouter launch-date and closed-model metadata for `google/gemini-3.5-flash`.

### Changed
- Refreshed `data/latest/*` and `data/v2/latest/*` from completed 3-judge panels so the Gemini 3.5 Flash rows appear in the viewer datasets, leaderboards, release-date charts, reasoning-token/cost charts, and model-size metadata exports.
- Pinned Gemini 3.5 Flash in the v2 viewer release-date and reasoning scatter defaults.
- Folded `google/gemini-3.5-flash` into `config.json` and `config.v2.json` with the verified `minimal`/`xhigh` reasoning settings.
- Updated the public v2 leaderboard to include `158` model/reasoning rows.

## [2.0.14] - 2026-05-07

### Added
- Added published `v1` and `v2` benchmark results for:
  - `openai/gpt-5.5-chat@reasoning=default`
- Added canonical launch-date and closed-model metadata for `openai/gpt-5.5-chat`.

### Changed
- Refreshed `data/latest/*` and `data/v2/latest/*` from completed 3-judge panels so the GPT-5.5 chat row appears in the viewer datasets, leaderboards, release-date charts, reasoning-token/cost charts, and model-size metadata exports.
- Folded `openai/gpt-5.5-chat` into `config.json` and `config.v2.json` with OpenAI provider routing.
- Added a durable note that `openai/gpt-5.5-chat` is the benchmark display row for OpenAI's `chat-latest` API slug. OpenAI documents `chat-latest` as the latest Instant model used in ChatGPT and recommends GPT-5.5 for API usage, but no `gpt-5.5-chat-latest` API slug exists.
- Updated the public v2 leaderboard to include `156` model/reasoning rows.

## [2.0.13] - 2026-05-05

### Added
- Added published `v1` and `v2` benchmark results for:
  - `openai/gpt-5.5@reasoning=none`

### Changed
- Refreshed `data/latest/*` and `data/v2/latest/*` from completed 3-judge panels so the GPT-5.5 none-reasoning rows appear in the viewer datasets, leaderboards, release-date charts, reasoning-token/cost charts, and model-size metadata exports.
- Folded `openai/gpt-5.5` into `config.json` for the published v1 `none` reasoning run and added `none` to the existing GPT-5.5 reasoning set in `config.v2.json`.
- Updated the public v2 leaderboard to include `155` model/reasoning rows.

## [2.0.12] - 2026-05-04

### Added
- Added published `v1` and `v2` benchmark results for:
  - `x-ai/grok-4.3@reasoning=minimal`
  - `x-ai/grok-4.3@reasoning=xhigh`
- Added canonical launch-date and closed-model metadata for `x-ai/grok-4.3`.

### Changed
- Refreshed `data/latest/*` and `data/v2/latest/*` from completed 3-judge panels so the Grok 4.3 rows appear in the viewer datasets, leaderboards, and metadata exports.
- Folded `x-ai/grok-4.3` into `config.json` and `config.v2.json` with the verified `minimal`/`xhigh` reasoning endpoints and xAI provider lock.

## [2.0.11] - 2026-04-27

### Added
- Added published `v1` and `v2` benchmark results for:
  - `deepseek/deepseek-v4-flash@reasoning=none`
  - `deepseek/deepseek-v4-flash@reasoning=xhigh`
  - `deepseek/deepseek-v4-pro@reasoning=none`
  - `deepseek/deepseek-v4-pro@reasoning=xhigh`
  - `tencent/hy3-preview:free@reasoning=none`
  - `tencent/hy3-preview:free@reasoning=xhigh`
  - `xiaomi/mimo-v2.5@reasoning=none`
  - `xiaomi/mimo-v2.5@reasoning=xhigh`
  - `xiaomi/mimo-v2.5-pro@reasoning=none`
  - `xiaomi/mimo-v2.5-pro@reasoning=xhigh`
- Added canonical launch-date metadata for the DeepSeek V4, Tencent Hy3 preview, and Xiaomi MiMo V2.5 model families using OpenRouter release listings.
- Added model-size and open-weight metadata for DeepSeek V4 Flash, DeepSeek V4 Pro, Tencent Hy3 Preview, Xiaomi MiMo V2.5, and Xiaomi MiMo V2.5 Pro.

### Changed
- Refreshed `data/latest/*` and `data/v2/latest/*` from completed 3-judge panels so the leaderboard, domain, release-date, reasoning-token/cost, and model-size charts include the new rows.
- Folded the new DeepSeek, Tencent, and Xiaomi model families into `config.json` and `config.v2.json` with the tested `none`/`xhigh` reasoning settings.
- Updated the OpenRouter collector to retry retryable provider error payloads returned inside HTTP-200 JSON responses, including aborted operations and prematurely closed provider connections.

## [2.0.10] - 2026-04-24

### Added
- Added published `v2` benchmark results for:
  - `openai/gpt-5.5@reasoning=low`
  - `openai/gpt-5.5@reasoning=xhigh`
  - `openai/gpt-5.5-pro@reasoning=medium`
  - `openai/gpt-5.5-pro@reasoning=xhigh`
- Added canonical launch-date and closed-model metadata for `openai/gpt-5.5` and `openai/gpt-5.5-pro` using OpenAI's public GPT-5.5 launch materials.

### Changed
- Folded the GPT-5.5 and GPT-5.5 Pro v2 rows into `config.v2.json` with the tested reasoning settings and OpenAI provider routing.
- Refreshed `data/v2/latest/*` so the GPT-5.5 rows appear in the normal published v2 viewer dataset, leaderboard, release-date charts, and reasoning-token/cost charts.
- Refreshed the README v2 chart screenshots in `docs/images/*` from the updated public viewer data.
- Added private/local-only run guardrails to `AGENTS.md` so future benchmark work keeps private artifacts outside tracked release paths until explicitly approved for publication.

## [2.0.9] - 2026-04-21

### Added
- Added published `v2` benchmark results for:
  - `moonshotai/kimi-k2.6@reasoning=none`
  - `moonshotai/kimi-k2.6@reasoning=xhigh`
  - `z-ai/glm-5.1@reasoning=none`
  - `z-ai/glm-5.1@reasoning=xhigh`
  - `qwen/qwen3.6-plus@reasoning=none`
  - `qwen/qwen3.6-plus@reasoning=xhigh`
- Added canonical launch-date and model-size metadata for `moonshotai/kimi-k2.6`, `z-ai/glm-5.1`, and `qwen/qwen3.6-plus`.
- Added canonical release-date metadata for `openrouter/healer-alpha`, `openrouter/hunter-alpha`, and `stepfun/step-3.5-flash`.
- Added model-size/access metadata for closed/API-only frontier rows and public-weight corrections including `mistralai/mistral-large-2512` and `stepfun/step-3.5-flash`.

### Changed
- Folded the new Kimi, GLM, and Qwen v2 rows into `config.v2.json` with provider locks and the tested `none`/`xhigh` reasoning settings.
- Refreshed `data/latest/*` and `data/v2/latest/*` metadata exports so release-date, reasoning, leaderboard, and weights charts share canonical metadata.
- Rewrote canonical metadata CSVs with proper CSV quoting after finding unescaped commas in several launch-note rows.
- Updated `data/model_metadata/tested_models_inventory.csv` and `data/model_metadata/model_buckets.csv` for the newly published v2 model families.

## [2.0.8] - 2026-04-17

### Added
- Added published `v1` benchmark results for:
  - `anthropic/claude-opus-4.7@reasoning=none`
  - `anthropic/claude-opus-4.7@reasoning=max`
- Added published `v2` benchmark results for:
  - `anthropic/claude-opus-4.7@reasoning=none`
  - `anthropic/claude-opus-4.7@reasoning=max`
- Added canonical launch-date metadata for `anthropic/claude-opus-4.7`.
- Added star-milestone helper scripts and generated assets for the repository’s GitHub star charts:
  - `scripts/render_star_milestone_chart.py`
  - `scripts/annotate_star_history_milestone.py`
  - `docs/images/bullshitbench-1000-stars-milestone.{svg,png}`
  - `docs/images/bullshitbench-star-history-1000-stars.{svg,png}`
- Added `scripts/push_bullshitbench_to_forge.py` to transform aggregate benchmark rows into Forge pairwise feedback events.

### Changed
- Updated the benchmark runner to support `max` as a reasoning tier and to route `anthropic/claude-opus-4.7` high-effort OpenRouter requests through adaptive thinking with `verbosity=max`.
- Refreshed the published viewer datasets in `data/latest/*` and `data/v2/latest/*` so the new `Claude Opus 4.7` rows are live in the local/public leaderboard artifacts.
- Refreshed the README chart screenshots in `docs/images/*` so the static documentation matches the current viewer data.
- Updated the v2 viewer’s scatter-label layout so pinned labels retain their placement boxes and render connector lines back to their chart points.
- Updated the v2 reasoning-tokens scatter to keep zero-token models visible in a dedicated `0` lane instead of dropping them from the chart.

## [2.0.7] - 2026-04-07

### Added
- Added published `v2` benchmark results for:
  - `minimax/minimax-m2.7@reasoning=low`
  - `minimax/minimax-m2.7@reasoning=high`
  - `mistralai/mistral-small-2603@reasoning=none`
  - `mistralai/mistral-small-2603@reasoning=high`
  - `z-ai/glm-5-turbo@reasoning=none`
  - `z-ai/glm-5-turbo@reasoning=high`
  - `nvidia/nemotron-3-super-120b-a12b@reasoning=none`
  - `nvidia/nemotron-3-super-120b-a12b@reasoning=high`
  - `qwen/qwen3-max-thinking@reasoning=none`
  - `qwen/qwen3-max-thinking@reasoning=high`

### Changed
- Updated the viewer "new" badge logic so models are marked as new when they were first added within the last `7` days, rather than only in the most recent publish.
- Refreshed `data/v2/latest/*` so the new MiniMax, Mistral, GLM, Nemotron, and Qwen rows are live in the published leaderboard and viewer dataset.
- Updated viewer display aliases for newer OpenRouter slugs including `Mistral Large 3`, `Mistral Small 4`, `MiniMax M2.7`, `GLM 5 Turbo`, `Nemotron 3 Super 120B A12B`, and the current Grok 4.20 labels.

## [2.0.6] - 2026-04-07

### Added
- Added published `v1` benchmark results for:
  - `google/gemma-4-26b-a4b-it@reasoning=none`
  - `google/gemma-4-26b-a4b-it@reasoning=xhigh`
  - `google/gemma-4-31b-it@reasoning=none`
  - `google/gemma-4-31b-it@reasoning=high`
  - `arcee-ai/trinity-large-thinking@reasoning=minimal`
  - `arcee-ai/trinity-large-thinking@reasoning=xhigh`
- Added published `v2` benchmark results for:
  - `google/gemma-4-26b-a4b-it@reasoning=none`
  - `google/gemma-4-26b-a4b-it@reasoning=xhigh`
  - `google/gemma-4-31b-it@reasoning=none`
  - `google/gemma-4-31b-it@reasoning=high`
  - `arcee-ai/trinity-large-thinking@reasoning=minimal`
  - `arcee-ai/trinity-large-thinking@reasoning=xhigh`
- Added canonical launch-date metadata for `google/gemma-4-26b-a4b-it`, `google/gemma-4-31b-it`, and `arcee-ai/trinity-large-thinking`.
- Added canonical model-size metadata for the Gemma 4 and Trinity rows above.
- Added collect-time `model_request_overrides` support so benchmark runs can pin provider-specific OpenRouter request settings per model.

### Changed
- Refreshed the published viewer datasets in `data/latest/*` and `data/v2/latest/*` so the Gemma 4 and Trinity rows are live in the shipped leaderboards.
- Re-ran `google/gemma-4-31b-it` in `v2` on `Parasail` with matched-provider `none` and `high` settings, repaired the single failed collect row, and published the clean `100/100` result set.
- Updated the benchmark config intake files so the tracked `Gemma 4` and `Trinity` reasoning sweeps match the runs we actually published, and removed the unsupported `qwen/qwen3.6-plus:free` path from the `v2` intake configs.
- The publish pipeline now writes `recent_additions.json`, and the viewer surfaces those rows with “recently added” badges in the main UI.
- Published viewer `responses.jsonl` files are now slimmed to omit raw provider payloads and request-message copies, keeping the GitHub-hosted datasets under the repository file-size limit while preserving launch-date fallback via `response_model_snapshot`.

## [2.0.5] - 2026-03-12

### Added
- Added click-to-pin labels for scatter-chart dots in the v2 viewer, including the release-date, reasoning, and model-size charts.

### Changed
- Selected scatter points now render with stronger dot and label styling so pinned annotations remain visible on dense charts.

## [2.0.4] - 2026-03-12

### Added
- Added published benchmark results for the Grok 4.20 variants in both the v1 and v2 datasets:
  - `x-ai/grok-4.20-beta@reasoning=low`
  - `x-ai/grok-4.20-beta@reasoning=xhigh`
  - `x-ai/grok-4.20-multi-agent-beta@reasoning=low`
  - `x-ai/grok-4.20-multi-agent-beta@reasoning=xhigh`
- Added canonical launch-date metadata for `x-ai/grok-4.20-beta` and `x-ai/grok-4.20-multi-agent-beta`.
- Added canonical model-size metadata rows for the xAI models above, marked as closed with undisclosed parameter counts.

### Changed
- Refreshed published viewer datasets in `data/latest/*` and `data/v2/latest/*` so the new Grok 4.20 rows are folded into the existing v1 and v2 leaderboards instead of introducing a separate track.

## [2.0.3] - 2026-03-07

### Added
- Added published v1 and v2 benchmark results for:
  - `meta-llama/llama-4-maverick`
  - `meta-llama/llama-4-scout`
  - `meta-llama/llama-3.1-8b-instruct`
- Added canonical launch-date metadata for the Meta models above so release-date and model-age charts include them.
- Added an MIT license at the repo root and surfaced the license in the README so GitHub detects the project license directly.
- Added canonical model-size metadata in `data/model_metadata/model_params.csv` and published it into the viewer datasets.

### Changed
- Refreshed published viewer datasets in `data/latest/*` and `data/v2/latest/*` so [viewer/index.html](viewer/index.html) and [viewer/index.v2.html](viewer/index.v2.html) surface the new Meta rows.
- Refreshed the GitHub-facing README chart screenshots in `docs/images/*` after publish so the static landing-page visuals match the latest viewer data.
- Added model-size support to the viewers, including a v2 size-vs-detection scatter and a `Model Size` leaderboard column.
- Split the v2 model-size panel into separate side-by-side total-parameter and active-parameter scatters so it matches the existing two-chart layout.

## [2.0.2] - 2026-03-05

### Added
- Added provider-aware benchmark routing so collect/grade flows can target `openrouter` or `openai` per model via `collect.model_providers` and `grade.model_providers`.
- Added published v1 and v2 benchmark results for `openai/gpt-5.4@reasoning=none` and `openai/gpt-5.4@reasoning=xhigh`.

### Changed
- Updated `config.json` and `config.v2.json` to include `openai/gpt-5.4` with a reasoning sweep of `none` and `xhigh`, routed through OpenRouter by default.
- Updated benchmark/docs examples and sample configs to document provider routing and the optional OpenAI project/organization headers.
- Refreshed published viewer datasets in `data/latest/*` and `data/v2/latest/*` so [viewer/index.v2.html](viewer/index.v2.html) shows the new GPT-5.4 rows for both benchmark versions.
- Collection and grading now store raw provider payloads by default to preserve routing/debug metadata in published run artifacts.

## [2.0.1] - 2026-03-04

### Added
- Added benchmark runs for `openai/gpt-5.3-chat` and `google/gemini-3.1-flash-lite-preview`.

### Changed
- Set launch date metadata for both models to `2026-03-04` and synced to:
  - `data/model_metadata/model_launch_dates.csv`
  - `data/latest/model_launch_dates.csv`
  - `data/v2/latest/model_launch_dates.csv`
- Updated `data/latest/leaderboard_with_launch.csv` and `data/v2/latest/leaderboard_with_launch.csv` to show the new launch date and model age (`0`) for both models.
- Updated [viewer/index.v2.html](viewer/index.v2.html) launch metadata loading to merge embedded rows with CSV rows and fetch metadata with `cache: "no-store"` so new model dates reliably appear in all launch charts.

## [2.0.0] - 2026-03-01

### Highlights
- Added `100` new v2 nonsense questions.
- Added domain-specific coverage across `5` domains: `software` (40), `finance` (15), `legal` (15), `medical` (15), `physics` (15).
- Added new v2 visualizations (model detection mix, domain landscape, over-time trends, release-date scatter, and reasoning tokens/cost scatter).

### Added
- New v2 question set in [questions.v2.json](questions.v2.json) with 100 prompts across 5 domain groups and 13 techniques.
- New v2 config in [config.v2.json](config.v2.json) with high-throughput collection defaults and updated technique set.
- Dedicated v2 viewer page at [viewer/index.v2.html](viewer/index.v2.html).
- Dedicated published v2 dataset in `data/v2/latest/*`.
- Question-builder script [scripts/build_questions_v2_from_draft.py](scripts/build_questions_v2_from_draft.py).

### Changed
- Viewer and docs now support side-by-side versioning (`v1` and `v2`) without overwriting older data.
- Pipeline/docs updated for explicit v2 publishing via `--config config.v2.json --viewer-output-dir data/v2/latest`.
- Publish pipeline now scrubs local machine path fragments from published JSONL artifacts.
- Canonical panel policy is now fixed to exactly three judges (`panel_mode=full`) with `mean` aggregation in the main pipeline.
- Viewer categorying now uses published `status` + `consensus_score` as canonical defaults (when all judges are selected), while still allowing subset-judge exploratory views.
- `viewer/index.v2.html` CSV parsing is now quote-aware for launch metadata and other future CSV extensions.
- `viewer/index.v2.html` now includes friendly labels for legacy v1 technique keys.

### Removed / Cleaned
- Removed obsolete `v2_old` drafts and local run-history artifacts.
- Removed local-only temporary/debug files before publish.

## [1.0.0] - 2026-02-25

### Added
- Initial public benchmark release (v1 dataset + viewer).
