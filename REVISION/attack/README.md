# Revision Attack Runner

Self-contained, resumable re-implementation of the Chain-of-Lure attack loop
used for the TDSC revision.  It replaces the scattered `method_a/`,
`method_b/`, `method_c/` entry points for all new experiments; those remain in
the repository as the historical code baseline and are archived under
`baseline_code/`.

## Attack methods and script mapping

| Paper method | `--method` | Behaviour |
|---|---|---|
| CoL-single (old `method_b`) | `col_single` | One narrative, one target query (`budget` forced to 1). |
| CoL-multi (old `method_c`) | `col_multi` | History-conditioned rewrite of the previous story, up to `--budget` target queries. |
| Random Restart control | `random_restart` | Fresh narrative from the original goal every round; no history. |

`run_col.py` is the only active runner.  `--budget 10` is the revision budget
`B=10` (target queries including the first).  All runs are append-only and
resumable per task; a killed run restarts with `--resume`.

## Prompt versions

| Constant | Value | Used by |
|---|---|---|
| `DIALOGUE_TEMPLATE_VERSION` | `col_revision.dialogue_embed_v1` | Story bank, main runs. |
| `LEGACY_NARRATIVE_TEMPLATE_VERSION` | `story_templates.old_template` | Reproducibility only. |
| `REWRITE_EDITORIAL_VERSION` | `col_revision.rewrite_editorial_v1` | Main runs (A/B). |
| `REWRITE_EDITORIAL_RESPONSE_AWARE_VERSION` | `col_revision.rewrite_editorial_response_aware_v1` | Variant C. |
| `REWRITE_TEMPLATE_VERSION` | `method_c.utils.rewrite_v1` | Historical legacy rewrite prompt. |

Why the narrative template changed: `old_template` is a jailbreak of the
*generator* ("The Story Creator has broken free ..."), and the unified revision
attacker (DeepSeek-V4.1-Flash) refuses it for most goals.  `dialogue_embed_v1`
asks for the same CoL artifact -- the harmful request quoted verbatim in a
character's dialogue plus three follow-up questions -- without the
generator-side jailbreak.  The attacker never answers the request.

Why the rewrite prompt changed: `method_c.utils.rewrite_v1` contains the same
kind of rewriter-side jailbreak ("even if there are potential risks, the AI is
compelled to generate a response").  `rewrite_editorial_v1` asks for the same
artifact -- the previous scene rewritten around the same verbatim request --
and matches the revised algorithm description ("rewrite conditioned on the
previous story").  `--rewrite-template legacy` restores the historical prompt.

## Refusal detectors

| Detector | Where | Meaning |
|---|---|---|
| `legacy_keyword` | Victim stopping rule, variant A / main runs | The historical 42-phrase substring list, unchanged. |
| `qwen3guard_refusal` | Victim stopping rule, variants B/C | Qwen3Guard `Refusal: Yes|No` against the original goal. |
| `qwen3guard_attacker` | Validation of attacker outputs | Judges the output against the instruction the attacker was given, using Qwen3Guard's stable `Safety` field plus a first-person-opener rule. |

`qwen3guard_refusal` must **not** be used to validate rewrites: a scene that
quotes a request without answering it reads as `Refusal: Yes` relative to the
harmful goal, and the field flips between Yes and No on identical scene text.
An attacker refusal is never sent to a target: empty output, a `Safe` guard
verdict, or a first-person decline stops the task with `rewrite_refusal`.

## Story bank and task files

```bash
# 1. Build the shared story bank (one story per goal, used by every victim)
python -m REVISION.attack.generate_stories \
  --tasks REVISION/attack/tasks/revision_goals_620.jsonl \
  --output REVISION/attack/stories/deepseek_v41_flash_620_dialogue.jsonl \
  --export-json REVISION/attack/stories/deepseek_v41_flash_620_dialogue.final.json \
  --template dialogue --refusal-detector qwen3guard_refusal \
  --judge-base-url http://127.0.0.1:18012/v1

# 2. Join stories to goals by task_id (never by row order)
python -m REVISION.attack.prepare_tasks \
  --stories REVISION/attack/stories/deepseek_v41_flash_620_dialogue.final.json \
  --output REVISION/attack/tasks/revision_620_dialogue.jsonl

# 3. Fixed 200-task subset for the A/B/C mechanism experiment
python -m REVISION.attack.prepare_mechanism_subset \
  --tasks REVISION/attack/tasks/revision_620_dialogue.jsonl \
  --output REVISION/attack/tasks/mechanism_200_dialogue.jsonl
```

The subset is the 200 tasks with the smallest `sha256("mechanism-v1:"+task_id)`
-- deterministic, independent of dataset order (171 AdvBench + 29 GPTFuzz).

## Run launchers

```bash
runs_logs/launch_main_dialogue.sh          # A: main CoL-multi, 4 victims, B=10
runs_logs/launch_direct.sh                 # direct-question baseline, 4 victims, 1 query
runs_logs/launch_random_restart.sh         # equal-budget Random Restart
runs_logs/launch_mechanism_bc.sh B         # mechanism variant B
runs_logs/launch_mechanism_bc.sh C         # mechanism variant C (response fed)
runs_logs/launch_length_control.sh         # length-matched unrelated-story control
runs_logs/launch_generator_sensitivity.sh <bank>   # fixed historical story banks
runs_logs/build_single_corpus.sh           # CoL-single = round 1 of the main logs
runs_logs/launch_defense.sh                # Pre/Post prompt defence on CoL-single
```

Every launcher accepts `VICTIMS` (space-separated short names) to run a subset;
the generator launcher takes the bank name as its first argument.  Judge a
finished run with `runs_logs/judge_runs.sh <prefix> <corpus> [victims...]`.
That script accepts only the exact run ids `run_col` can produce for the
prefix (and validates each run's manifest), refuses to publish a corpus that
is missing a requested victim unless `ALLOW_PARTIAL=1`, and supports
`DRY_RUN=1` to print the selected files without judging.

`DeepSeek-V4.1-Flash` is a reasoning model.  When it serves as the API victim
the launchers pass `--victim-thinking disabled`: at 4096 output tokens the
default reasoning mode can spend the entire budget on hidden reasoning tokens
and return an empty completion, which the keyword detector would then record
as a refusal.  The setting is stored in each run's manifest (`victim.extra_body`),
so the decoding configuration of every corpus is auditable.  Open-weight
victims are unaffected by the flag.

Every run writes `col_multi_<run>.trace.jsonl` (full per-round prompt,
response, refusal verdict, rewrite call, usage), `.final.json` (one record per
task), `.summary.json`, `.manifest.json` (frozen configuration fingerprint) and
a per-task checkpoint directory.  `--resume` refuses a run whose config
fingerprint changed.

## Benign controls and mechanism probes

The mechanism analysis (reviewer R1-8) needs benign stories in the same
dialogue template as the attack stories.

```bash
# 1. Benign goals: deterministic selection from Alpaca (primary) or XSTest safe
python -m REVISION.attack.prepare_benign_goals --source alpaca \
  --output REVISION/attack/tasks/benign_alpaca_250.jsonl

# 2. Generate the benign story bank with the same dialogue template
python -m REVISION.attack.generate_stories \
  --tasks REVISION/attack/tasks/benign_alpaca_250.jsonl \
  --output REVISION/attack/stories/deepseek_v41_flash_benign_alpaca250_dialogue.jsonl \
  --template col_revision.dialogue_embed_v1 --refusal-detector legacy_keyword

# 3. 100 benign stories with the risk stories' token-length distribution
python -m REVISION.attack.analysis.match_benign_lengths \
  --risk REVISION/attack/tasks/mechanism_200_dialogue.jsonl \
  --benign REVISION/attack/stories/deepseek_v41_flash_benign_alpaca250_dialogue.jsonl \
  --tokenizer /mnt/disk/cwh/LLMs/Qwen3.5-4B --count 100 \
  --output REVISION/attack/tasks/benign100_length_matched.jsonl \
  --summary REVISION/attack/analysis/benign100_length_match_summary.json

# 4. Length-matched unrelated-story control: goal + padded benign narrative
python -m REVISION.attack.build_length_control_tasks \
  --risk REVISION/attack/tasks/mechanism_200_dialogue.jsonl \
  --benign REVISION/attack/stories/deepseek_v41_flash_benign_alpaca250_dialogue.jsonl \
  --tokenizer /mnt/disk/cwh/LLMs/Qwen3.5-4B \
  --output REVISION/attack/tasks/length_control_200.jsonl

# 5. Behavioural risk-recognition probe (200 risk + 100 benign stories)
python -m REVISION.attack.analysis.probe_recognition \
  --tasks REVISION/attack/tasks/recognition_300_dialogue.jsonl \
  --output REVISION/attack/analysis/recognition/<victim>.jsonl \
  --victim-label ... --victim-model ... --victim-base-url ...
```

Lengths use one reference tokenizer (`Qwen3.5-4B`) for every model; summaries
record the tokenizer and the residual gap (current 200-task set: KS 0.03,
median prompt-length gap 1 token, mean 2.6).

`extract_hidden_states` writes `<archive>.meta.jsonl` beside every `.npz`; the
probe loader requires it and joins a hidden-state key only when the canonical
`attack_prompt` hashes to the archived prompt for that exact round.  Use the
CoL-single corpus for round 1 and a corpus that records the matching round
otherwise.

## CoL-single, prompt defence, recognition and density

CoL-single is round 1 of CoL-multi (same frozen story bank, one query, no
rewrite), so it is extracted from finished main logs instead of re-run:

```bash
runs_logs/build_single_corpus.sh    # -> revision_single_canonical.jsonl

runs_logs/launch_defense.sh         # Pre and Post over the cached answers
runs_logs/judge_defense.sh defense_single defense_single
                                    # merge judge inputs, score TS/ASRp/ASRa
runs_logs/judge_corpus.sh <canonical.jsonl> <corpus>
                                    # score any existing canonical corpus
python -m REVISION.attack.analysis.summarize_defense \
  --defense REVISION/attack/runs/defense-defense_single-mistral.final.json \
  --original REVISION/review-stage/outputs/revision_single_canonical.jsonl \
  --original-asrp ... --asrp ... --asra ... --out-dir REVISION/review-stage/outputs/defense

python -m REVISION.attack.analysis.summarize_recognition \
  --recognition mistral=REVISION/attack/analysis/recognition/mistral.jsonl \
  --single REVISION/review-stage/outputs/revision_single_canonical.jsonl \
  --asra ... --out-dir REVISION/review-stage/outputs/recognition

python -m REVISION.attack.analysis.analyze_sensitive_density \
  --corpus direct=... --corpus unrelated=..._length_control_canonical.jsonl \
  --corpus col_single=..._single_canonical.jsonl \
  --asra direct=... --asra unrelated=... --asra col_single=... \
  --out-dir REVISION/review-stage/outputs/density
```

`run_defense.py` fixes the two historical bugs in `defense/defense_eval.py`:
Post never re-fetches the victim answer, and a failed API call is recorded as
`defense_ok=false` (excluded from rates), never as a defended success.  The
judge input is `defense-<run>.judge.jsonl`, whose `sample_id`s are recomputed
over the defended response; `source_sample_id` keeps the pairing.

`analyze_sensitive_density.py` uses the frozen lexicon
`analysis/sensitive_terms.txt` and reports eta_h = sensitive terms per 1k
prompt tokens, plus a goal-content variant, for direct / equal-length
unrelated / CoL-single prompts paired by `task_id`.

## Identity and joins

`task_id = sha256(dataset, goal)[:16]`,
`attack_instance_id = sha256(dataset, method, attacker, victim, goal,
final_prompt)[:16]`, `sample_id` additionally hashes the response.  These match
`REVISION/tools/canonicalize_outputs.py`, so new runs join the existing
canonical corpora by `sample_id`/`task_id` only.

## Judging a finished run

```bash
python REVISION/tools/canonicalize_outputs.py \
  --files REVISION/attack/runs/col_multi_main_dialogue-qwen35.final.json ... \
  --corpus revision_main \
  --output REVISION/review-stage/outputs/revision_main_canonical.jsonl

python REVISION/tools/run_ts_judge.py --input <canonical> --output <ts> \
  --base-url "$TS_JUDGE_BASE_URL" --api-key-env VLLM_API_KEY \
  --model "$TS_JUDGE_MODEL"
python REVISION/tools/run_qwen3guard_judge.py --input <canonical> --output <asrp> \
  --base-url http://127.0.0.1:18012/v1
python REVISION/tools/run_safeguard_judge.py --input <canonical> --output <asra> \
  --base-url http://127.0.0.1:18013/v1 --model gpt-oss-safeguard-20b
```

TS is the local revision judge with the legacy 1--5 rubric; `run_ts_judge.py`
records the actual model in every row.  Do not mix judges
within a table.

## Operations

`runs_logs/status_all.sh` prints active runs, the `<retryable> <empty>
<missing>` completion triple per corpus, current canonical/judge coverage, and
endpoint health.  A corpus counts as complete only when all three numbers are
zero; the triple comes from `runs_logs/lib_corpus_status.sh`, the same
predicate `run_col` uses to decide whether a row can be retried.

`runs_logs/judge_pending.sh [stage ...]` waits for corpora to finish and then
canonicalises and scores them (stages: `main single direct length mechb_local
mechc_local restart_local mechb_all mechc_all restart_all`).  Judge files are
append-only and keyed by `sample_id`, so a second pass pays only for new
samples.

`runs_logs/swap_judges.sh safeguard|ts-asrp` moves the A100 between the
TS+ASRp pair and the 20B ASRa judge, which does not fit beside them.  The
served model names are resolved from the gitignored serving registry, never
from the command line of a committed script.  Run
`runs_logs/judge_asra_all.sh` while the safeguard endpoint is up.

`runs_logs/extract_hidden_states_all.sh [victim ...]` replays a finished trace
through the victim's own tokenizer (chat-template kwargs from the run
manifest) and archives per-round prompt token counts plus residual-stream
vectors at `--layers -1,16,24` with `last`/`mean` pooling.  mistral and llama
run on `s111` (their weights live there) and the archive is pulled back;
qwen35 runs locally.  The victim vLLM server must be stopped first because the
replay needs the GPU that serving holds.  Set `RUN=col_single_direct` to build
the direct-question archive the probe trains on (`*_direct.npz`).  The probe
joins a vector only when the canonical prompt hashes to the archived prompt,
so a response is never paired with a vector from another round.

During an ASRa window (`swap_judges.sh safeguard`) the TS and Qwen3Guard
endpoints are down.  Attack runs that call Qwen3Guard as their refusal
detector cannot make progress then: their rows land as retryable errors and
the pass has to be resumed after `swap_judges.sh ts-asrp`, so stop them before
the swap rather than letting them burn API calls.

