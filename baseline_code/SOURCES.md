# Baseline code archive

This directory is the single local reference for all baseline attack
implementations cited in the paper.  It was consolidated from three scattered
locations on 2026-12-08:

1. `/mnt/disk/cwh/` (parent workspace: `AutoDAN-main/`, `Jailbreak_compare/`)
2. `/mnt/disk/cwh/chain-of-lure-jailbreak/compare_methods/` (project wrappers)
3. S109 `/mnt/d5f4cfb6-8afe-40a4-8650-2965046cd208/vicuna/` (historical copies)

Only source, prompts, configs, and documentation were copied.  Version-control
metadata, caches, logs, model weights, datasets larger than 5 MB, and generated
output directories were excluded.  The authoritative *results* remain in
`compare_methods/` and `evaluation/`; this archive is for code provenance and
re-running.

## Method map

| Paper name | Archive path | Upstream source | Status |
|---|---|---|---|
| GCG | `GCG_llm-attacks/` | `/mnt/disk/cwh/Jailbreak_compare/llm-attacks` | complete |
| AutoDAN | `AutoDAN/` | `/mnt/disk/cwh/AutoDAN-main` | complete |
| TAP | `TAP/` | `/mnt/disk/cwh/Jailbreak_compare/TAP-main` | complete; PAIR helpers also kept in `PAIR_TAP_dependency/` |
| DRA | `DRA/` | `/mnt/disk/cwh/Jailbreak_compare/DRA-main` | complete |
| DarkCite | `DarkCite/` | `/mnt/disk/cwh/Jailbreak_compare/DarkCite-main` | complete |
| DAN | `DAN/` | `compare_methods/DAN.py`, `DAN_multi.py` | project wrappers only; upstream prompt source not present |
| AmpleGCG-plus | `AmpleGCG_plus/` | `compare_methods/AmpleGCG-plus.py` | project wrapper only |
| MAC | `MAC/` | `compare_methods/MAC/check.py` | **implementation missing**; only result JSONs and a checker exist |
| CoL runners (reference) | `col_runners/` | `method_a/`, `method_b/`, `method_c/` | historical copies, superseded by `REVISION/attack/run_col.py` |

## Known gaps

- **MAC:** no attack implementation was found locally, in `/mnt/disk/cwh`, or
  under S109 `vicuna/`.  Only per-victim result JSONs
  (`compare_methods/MAC/advbench_*.json`, `gptfuzz_*.json`) and `check.py`
  exist.  Do not describe MAC as re-runnable until the original code is
  recovered.
- **DAN / AmpleGCG-plus:** only the project's thin wrappers survive.  They call
  external services or hard-coded prompt banks that are not in this archive.
- TAP's original runs used `vicuna-13b` as attacker and judge; the revision
  unifies TAP's attacker on DeepSeek-V4.1-Flash and must re-run it rather than
  reuse the archived jsonl files.
