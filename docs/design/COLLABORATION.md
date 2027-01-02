# Several engines on one question

Used by `adaptive-gpu collaborate` and the function `ha_collaborate`, not by `hydroxl chat`. The code is in `src/collaboration/`.
*Colibri* is a small checker in `src/colibri/` that counts loops and compares brackets in program code. It is not a language model.

HeteroAccel does not blindly run all three engines on every prompt, nor does it merely pick one engine and ignore the others on complex analytical tasks:

| Query Category | Selected Engines | Execution Topology | Why |
|---|---|---|---|
| `SIMPLE_FACTUAL_QA` *(e.g. `"What is the capital of France?"`)* | `HydroXL` (`1` task, `1` wave) | Single-engine fast path (`~2.8–3.7 s`) | Short factual prompt with no code or structural verification requirements; `llama.cpp` and `Colibri` are explicitly recorded in `rejected_candidates` to avoid unnecessary startup overhead. |
| `MODEL_METADATA_INSPECTION` *(e.g. `"Inspect GGUF metadata and GQA head ratio"`)* | `Colibri` (`1` task, `1` wave) | Single-engine deterministic path (`~85–119 ms`, `82 MB` RSS) | Pure GGUF header/tensor structural inspection requires zero neural weight loading. |
| `STATIC_COMPLEXITY_ONLY` *(e.g. `"Static loop nesting depth only: ..."`)* | `Colibri` (`1` task, `1` wave) | Single-engine deterministic path (`< 50 ms`) | Deterministic AST/token loop analysis without LLM generation. |
| `CODE_GENERATION_AND_COMPLEXITY` / `ALGORITHMIC_DESIGN_AND_VERIFICATION` / `HYBRID_REASONING_AND_STRUCTURAL_VALIDATION` | `HydroXL` + `llama.cpp` + `Colibri` (`3` tasks, `2` waves) | **Wave 0 (Parallel):** `HydroXL` (`CPU`) + `llama.cpp` (`Vulkan GPU`)<br>**Wave 1 (Dependent):** `Colibri` (`CPU`) | `HydroXL` and `llama.cpp` execute concurrently across heterogeneous devices (CPU + Vulkan GPU); their intermediate outputs (`233+ bytes`) flow into `Colibri` in Wave 1 for structural & algorithmic verification before `ResultFusionEngine` fuses all three outputs. |

## Joining the results

`ResultFusionEngine` enforces deterministic structural precedence over probabilistic neural agreement:
- **Sanitization:** NaN, negative, or `> 1.0` confidence scores are clamped to `[0.0, 1.0]`; empty, malformed, unvalidated, or repetitive loop outputs are filtered out and flagged in `validation_warnings`.
- **Contradiction Detection & Structural Precedence:** If both neural engines (`HydroXL` and `llama.cpp`) claim `O(N)` linear complexity for a triply-nested loop while `Colibri` proves `O(N^3)` (`max_loop_nesting_depth = 3`), `ResultFusionEngine` logs the contradiction warning and ranks `Colibri`'s verified structural proof **above** the 2-vs-1 neural majority.
