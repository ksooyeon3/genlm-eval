# spider_grid_eval.py
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import json
import csv
import time
import asyncio
from datetime import datetime
from pathlib import Path

from genlm.control import PromptedLLM, direct_token_sampler, BoolCFG, AWRS
from genlm.eval import ModelOutput, ModelResponse, run_evaluation
from genlm.eval.domains.spider import (
    default_prompt_formatter, SpiderDataset, SpiderEvaluator, SpiderTableColumnVerifier
)

# ----------------------------
# Paths (EDIT THESE)
# ----------------------------
SPIDER_DATA_DIR = "/mnt/home/sykim/spider_data"
SPIDER_GRAMMARS = "/mnt/home/sykim/genlm-eval/genlm-eval/assets/spider/grammars.json"
RESULTS_ROOT = "spider_llama_results_with_critic_1022"  # a folder will be created


# --- add this small helper near the top (e.g., after imports) ---
def _append_summary_row(summary_csv: Path, fieldnames: list[str], row: dict):
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    file_exists = summary_csv.exists()
    with open(summary_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        # ensure all keys exist
        safe_row = {k: row.get(k, "") for k in fieldnames}
        writer.writerow(safe_row)

# ----------------------------
# Dataset variants
# ----------------------------
dataset_zeroshot = SpiderDataset.from_spider_dir(
    SPIDER_DATA_DIR,
    grammar_json_path=SPIDER_GRAMMARS,
    few_shot_example_ids=[],     # true zero-shot
)

dataset_two_shots = SpiderDataset.from_spider_dir(
    SPIDER_DATA_DIR,
    grammar_json_path=SPIDER_GRAMMARS,
    few_shot_example_ids=[0, 1],
)

dataset_three_shots = SpiderDataset.from_spider_dir(
    SPIDER_DATA_DIR,
    grammar_json_path=SPIDER_GRAMMARS,
    few_shot_example_ids=[0, 1, 2],
)

dataset_ten_shots = SpiderDataset.from_spider_dir(
    SPIDER_DATA_DIR,
    grammar_json_path=SPIDER_GRAMMARS,
    few_shot_example_ids=list(range(10)),  # [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
)

dataset_fifty_shots = SpiderDataset.from_spider_dir(
    SPIDER_DATA_DIR,
    grammar_json_path=SPIDER_GRAMMARS,
    few_shot_example_ids=list(range(50)),  # [0, 1, 2, ..., 49]
)

DATASETS = {
    # "three_shots": dataset_three_shots,
    # "two_shots": dataset_two_shots, 
    "three_shots": dataset_three_shots,
    # "ten_shots": dataset_ten_shots,
    # "fifty_shots" : dataset_fifty_shots
}

# Shared evaluator (works for all)
EVALUATOR = SpiderEvaluator(SPIDER_DATA_DIR)

# ----------------------------
# LLM (shared)
# Tip: set temperature if you want diversity.
# ----------------------------
LLM = PromptedLLM.from_name("meta-llama/Llama-3.2-1B", backend="hf", eos_tokens=[b"\n", b"\n\n"])

# ----------------------------
# Model functions
# ----------------------------

def _get_spider_tables(instance):
    # Spider instances in different repos/branches sometimes expose tables under different names.
    for attr in ("schema_tables", "tables", "table_metadata"):
        if hasattr(instance, attr) and getattr(instance, attr):
            return getattr(instance, attr)
    raise AttributeError(
        "Could not find schema tables on the Spider instance. "
        "Tried: schema_tables, tables, table_metadata."
    )


async def model_awrs_with_critic_5(instance, output_dir, replicate):
    # 1) Prompt the LM for this instance
    LLM.prompt_ids = default_prompt_formatter(
        LLM.model.tokenizer, instance, use_chat_format=False
    )

    # 2) Hard constraint (target) via CFG mask
    grammar_potential = BoolCFG.from_lark(instance.lark_grammar).coerce(LLM, f=b"".join)


    # 3) AWRS sampler with critic
    #    - proposal uses the critic for lookahead (ℓ_eff)
    #    - importance weights still use the true target (masked LM with CFG; ℓ_exp)
    sampler = AWRS(LLM, grammar_potential)
    
    # 4) Critic that checks column/table validity as we decode
    tables = _get_spider_tables(instance)
    critic = SpiderTableColumnVerifier(
        grammar=instance.lark_grammar,
        tables=tables,
        verbosity=0,
    ).coerce(sampler.target, f=b"".join)

    # 5) Run SMC
    sequences = await sampler.smc(
        n_particles=5,
        ess_threshold=0.5,
        max_tokens=100,
        critic = critic
    )

    # 6) Package results
    return ModelOutput(
        responses=[
            ModelResponse(response=seq, weight=wt)
            for seq, wt in sequences.decoded_posterior.items()
        ]
    )
    
async def model_awrs_with_critic_10(instance, output_dir, replicate):
    # 1) Prompt the LM for this instance
    LLM.prompt_ids = default_prompt_formatter(
        LLM.model.tokenizer, instance, use_chat_format=False
    )
    # 2) Hard constraint (target) via CFG mask
    grammar_potential = BoolCFG.from_lark(instance.lark_grammar).coerce(LLM, f=b"".join)

    # 3) AWRS sampler with critic
    #    - proposal uses the critic for lookahead (ℓ_eff)
    #    - importance weights still use the true target (masked LM with CFG; ℓ_exp)
    sampler = AWRS(LLM, grammar_potential)
    
    # 4) Critic that checks column/table validity as we decode
    tables = _get_spider_tables(instance)
    critic = SpiderTableColumnVerifier(
        grammar=instance.lark_grammar,
        tables=tables,
        verbosity=0,
    ).coerce(sampler.target, f=b"".join)

    # 5) Run SMC
    sequences = await sampler.smc(
        n_particles=10,
        ess_threshold=0.5,
        max_tokens=100,
        critic = critic
    )

    # 6) Package results
    return ModelOutput(
        responses=[
            ModelResponse(response=seq, weight=wt)
            for seq, wt in sequences.decoded_posterior.items()
        ]
    )
async def model_awrs_with_critic_20(instance, output_dir, replicate):
    # 1) Prompt the LM for this instance
    LLM.prompt_ids = default_prompt_formatter(
        LLM.model.tokenizer, instance, use_chat_format=False
    )

    # 2) Hard constraint (target) via CFG mask
    grammar_potential = BoolCFG.from_lark(instance.lark_grammar).coerce(LLM, f=b"".join)

    

    # 3) AWRS sampler with critic
    #    - proposal uses the critic for lookahead (ℓ_eff)
    #    - importance weights still use the true target (masked LM with CFG; ℓ_exp)
    sampler = AWRS(LLM, grammar_potential)
    
    # 4) Critic that checks column/table validity as we decode
    tables = _get_spider_tables(instance)
    critic = SpiderTableColumnVerifier(
        grammar=instance.lark_grammar,
        tables=tables,
        verbosity=0,
    ).coerce(sampler.target, f=b"".join)

    # 5) Run SMC
    sequences = await sampler.smc(
        n_particles=20,
        ess_threshold=0.5,
        max_tokens=100,
        critic = critic
    )

    # 6) Package results
    return ModelOutput(
        responses=[
            ModelResponse(response=seq, weight=wt)
            for seq, wt in sequences.decoded_posterior.items()
        ]
    )


async def model_awrs_with_critic_50(instance, output_dir, replicate):
    # 1) Prompt the LM for this instance
    LLM.prompt_ids = default_prompt_formatter(
        LLM.model.tokenizer, instance, use_chat_format=False
    )

    # 2) Hard constraint (target) via CFG mask
    grammar_potential = BoolCFG.from_lark(instance.lark_grammar).coerce(LLM, f=b"".join)

    

    # 3) AWRS sampler with critic
    #    - proposal uses the critic for lookahead (ℓ_eff)
    #    - importance weights still use the true target (masked LM with CFG; ℓ_exp)
    sampler = AWRS(LLM, grammar_potential)
    
    # 4) Critic that checks column/table validity as we decode
    tables = _get_spider_tables(instance)
    critic = SpiderTableColumnVerifier(
        grammar=instance.lark_grammar,
        tables=tables,
        verbosity=0,
    ).coerce(sampler.target, f=b"".join)

    # 5) Run SMC
    sequences = await sampler.smc(
        n_particles=50,
        ess_threshold=0.5,
        max_tokens=100,
        critic = critic
    )

    # 6) Package results
    return ModelOutput(
        responses=[
            ModelResponse(response=seq, weight=wt)
            for seq, wt in sequences.decoded_posterior.items()
        ]
    )

MODELS = {
    # "model_awrs_with_critic_5": model_awrs_with_critic_5,
    "model_awrs_with_critic_50": model_awrs_with_critic_50,
}

# ----------------------------
# Utilities
# ----------------------------
def make_run_dir(root: str, ds_name: str, model_name: str) -> Path:
    path = Path(root) / f"{ds_name}__{model_name}"
    path.mkdir(parents=True, exist_ok=True)
    return path

def save_json(obj, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

# ----------------------------
# Grid runner
# ----------------------------
async def run_one_combo(
    ds_name: str,
    dataset: SpiderDataset,
    model_name: str,
    model_fn,
    evaluator: SpiderEvaluator,
    max_instances: int = 5,
    n_replicates: int = 10,
) -> dict:
    """Run a single (dataset, model) combo, time it, persist results into its own folder."""
    out_dir = make_run_dir(RESULTS_ROOT, ds_name, model_name)

    start = time.perf_counter()
    results = await run_evaluation(
        dataset=dataset,
        model=model_fn,
        evaluator=evaluator,
        max_instances=max_instances,
        n_replicates=n_replicates,
        verbosity=1,
        output_dir=str(out_dir),
    )
    wall = time.perf_counter() - start
    
    average_weighted_accuracy = results['average_weighted_accuracy']
    all_instance_results = results['all_instance_results']
    all_instance_outputs = results['all_instance_outputs']

    # Persist a small metadata file alongside run_evaluation’s own outputs
    meta = {
        "dataset": ds_name,
        "model": model_name,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_time_sec": wall,
        "max_instances": max_instances,
        "n_replicates": n_replicates,
        "average_weighted_accuracy" : average_weighted_accuracy
    }
    save_json(meta, out_dir / "meta.json")

    # Best-effort: serialize a text view of results for quick inspection
    with open(out_dir / "results.txt", "w", encoding="utf-8") as f:
        f.write(str(results))

    return meta

async def main():
    # Adjust these knobs as you like
    max_instances = 5      # how many Spider items per dataset
    n_replicates = 100     # how many repeats per item

    Path(RESULTS_ROOT).mkdir(parents=True, exist_ok=True)

    # --- FIXED: initialize in-memory accumulator AND a CSV path we append to ---
    summary_rows = []
    summary_csv = Path(RESULTS_ROOT) / "summary.csv"
    fieldnames = [
        "dataset",
        "model",
        "timestamp",
        "wall_time_sec",
        "max_instances",
        "n_replicates",
        "average_weighted_accuracy",
        "error",
    ]

    # Run combos sequentially to avoid memory spikes / GPU contention.
    for ds_name, ds in DATASETS.items():
        for model_name, model_fn in MODELS.items():
            print(f"\n=== Running: dataset={ds_name}, model={model_name} ===")
            try:
                meta = await run_one_combo(
                    ds_name,
                    ds,
                    model_name,
                    model_fn,
                    EVALUATOR,
                    max_instances=max_instances,
                    n_replicates=n_replicates,
                )
                summary_rows.append(meta)

                # --- FIXED: write immediately after finishing one combo ---
                out_row = dict(meta)
                out_row["error"] = ""
                _append_summary_row(summary_csv, fieldnames, out_row)

                print(
                    f"Finished: {ds_name} × {model_name} in {meta['wall_time_sec']:.2f}s"
                )
            except Exception as e:
                # Log failures but keep going
                err_row = {
                    "dataset": ds_name,
                    "model": model_name,
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "wall_time_sec": None,
                    "max_instances": max_instances,
                    "n_replicates": n_replicates,
                    "average_weighted_accuracy": None,
                    "error": repr(e),
                }
                summary_rows.append(err_row)

                # --- FIXED: append the error row immediately ---
                _append_summary_row(summary_csv, fieldnames, err_row)

                print(f"ERROR in {ds_name} × {model_name}: {e!r}")

    # --- FIXED: we already appended incrementally; no need to rewrite the whole CSV ---
    print(f"\nSummary rows were appended to {summary_csv.resolve()}")


if __name__ == "__main__":
    asyncio.run(main())
