import os
import json
import argparse
import re
import multiprocessing
from tqdm import tqdm
import textwrap

# --- Dependencies ---
import litellm
from loguru import logger

# --- Scientific computing libraries ---
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')  # Disable RDKit warnings
from rdkit.DataStructs import FingerprintSimilarity
from rdkit.Chem import AllChem
import numpy as np

# ==============================================================================
# 1. Global Variables & Setup
# ==============================================================================
# These will be initialized in main() and inherited by subprocesses (when multiprocessing is used)
golden_examples = []
golden_examples_fps = []


def _sanitize_api_key(k: str) -> str:
    """Sanitize API keys copied from terminals/docs."""
    if not k:
        return k
    k = k.strip()
    # remove wrappers like <sk-...> or 'sk-...' or "sk-..."
    k = re.sub(r'^[<"\']+|[>"\']+$', '', k).strip()
    # remove accidental CR/LF
    k = k.replace("\r", "").replace("\n", "")
    return k


def setup_globals(golden_examples_path: str, model_name: str):
    """Initialize provider keys (from env) and load golden examples.

    IMPORTANT: Do NOT hardcode keys in this file.
    Only require the key needed for the selected model.
    """
    global golden_examples, golden_examples_fps

    model_l = (model_name or "").lower()

    # ---------- Provider key checks (only what you need) ----------
    if "deepseek" in model_l:
        # Some environments only set OPENAI_API_KEY. Provide a safe fallback.
        if "DEEPSEEK_API_KEY" not in os.environ and "OPENAI_API_KEY" in os.environ:
            os.environ["DEEPSEEK_API_KEY"] = os.environ["OPENAI_API_KEY"]

        k = _sanitize_api_key(os.environ.get("DEEPSEEK_API_KEY", ""))
        if not k:
            logger.error("Environment variable DEEPSEEK_API_KEY not set.")
            logger.error("Example: export DEEPSEEK_API_KEY='sk-xxxx'")
            raise SystemExit(1)
        os.environ["DEEPSEEK_API_KEY"] = k
        logger.info("DeepSeek client configured, using DEEPSEEK_API_KEY from environment variables.")

    if "gemini" in model_l:
        k = _sanitize_api_key(os.environ.get("GEMINI_API_KEY", ""))
        if not k:
            logger.error("Environment variable GEMINI_API_KEY not set.")
            logger.error("Example: export GEMINI_API_KEY='AIza...'")
            raise SystemExit(1)
        os.environ["GEMINI_API_KEY"] = k
        logger.info("LiteLLM configured, using GEMINI_API_KEY from environment variables.")

    if ("deepseek" not in model_l) and ("gemini" not in model_l):
        logger.warning(
            f"Model '{model_name}' is not recognized as gemini/deepseek. "
            f"Make sure required API keys are set for this provider."
        )

    # ---------- Golden Examples Setup ----------
    try:
        with open(golden_examples_path, 'r', encoding='utf-8') as f:
            golden_examples = json.load(f)

        golden_examples_fps = []
        for example in golden_examples:
            mol = Chem.MolFromSmiles(example.get('source', ''))
            if mol:
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
                golden_examples_fps.append(fp)
            else:
                golden_examples_fps.append(None)
        logger.info(f"Successfully loaded {len(golden_examples)} golden examples.")
    except Exception as e:
        logger.error(f"Failed to load or parse golden examples file {golden_examples_path}: {e}")
        raise SystemExit(1)


# ==============================================================================
# 2. Prompt Engineering Functions
# ==============================================================================
def create_system_prompt() -> str:
    return textwrap.dedent("""
    You are an expert medicinal chemist and a computational chemist. Your primary skill is analyzing molecular structures to identify parts that are synthetically challenging and proposing minimal, chemically sound modifications to improve their synthesizability while preserving key pharmacophoric features.

    [TASK]
    You will be given a source molecule with atom map numbers. Your tasks are:
    1.  **Reason Step-by-Step**: First, analyze the molecule to identify synthetically problematic substructures. Then, propose a chemically sound modification.
    2.  **Output Edits**: Second, translate your proposed modification into a sequence of machine-readable commands in a JSON list.

    [OUTPUT FORMAT]
    You MUST provide your response in the following strict format. Do not add any text before '[REASONING]' or after the final '```'.

    [REASONING]
    Your detailed, step-by-step thinking process goes here. Explain what is wrong with the molecule and why your proposed fix is better.

    [EDITS]
    ```json
    [
        ["COMMAND_1", "ARG_1", ...],
        ["COMMAND_2", "ARG_1", ...],
        ["STOP"]
    ]
    ```

    [COMMANDS SPECIFICATION]
    You must generate a JSON list of commands. Each command is a list. The available commands are:

    ["DEL_ATOM", <int: map_num>]
    Deletes the atom with the specified map number.

    ["MUTATE_ATOM", <int: map_num>, "<str: new_symbol>"]
    Changes the element of the atom with the specified map number to the new symbol (e.g., "O", "N").

    ["ADD_ATOM", <int: new_id>, "<str: symbol>"]
    Adds a new atom. <new_id> must be an integer >= 500. Use unique, incrementing IDs for each new atom (500, 501, 502...).

    ["DEL_BOND", <int: map_num1>, <int: map_num2>]
    Deletes the bond between the two specified atoms.

    ["ADD_BOND", <int: id1>, <int: id2>, "<str: bond_type>"]
    Adds a bond between two atoms. id1 and id2 can be original map numbers or new atom IDs (>= 500). bond_type can be "SINGLE", "DOUBLE", "TRIPLE", or "AROMATIC".

    ["CHANGE_BOND", <int: map_num1>, <int: map_num2>, "<str: new_bond_type>"]
    Changes the type of an existing bond.

    ["SET_CHIRAL", <int: id>, "<str: chiral_tag>"]
    Sets the chirality of an atom. id can be an original map number or a new atom ID. chiral_tag can be "CW" (clockwise) or "CCW" (counter-clockwise).

    ["SET_BOND_STEREO", <int: id1>, <int: id2>, "<str: stereo_code>", <int: ref_id1>, <int: ref_id2>]
    Sets the stereochemistry of a double bond between atoms id1 and id2. stereo_code can be "E" or "Z".

    ["STOP"]
    This command must always be the last one in the sequence.
    """)


def get_similar_examples(smiles: str, top_k: int) -> list:
    mol = Chem.MolFromSmiles(smiles)
    if not mol:
        return []
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)

    sims = []
    for sm_fp in golden_examples_fps:
        sims.append(FingerprintSimilarity(fp, sm_fp) if sm_fp else 0)

    sims = np.array(sims)
    if len(sims) == 0:
        return []
    top_k = max(0, min(int(top_k), len(sims)))
    if top_k == 0:
        return []
    top_k_indices = sims.argsort()[-top_k:][::-1]
    return [golden_examples[i] for i in top_k_indices]


def format_example(example: dict) -> str:
    edits_str = json.dumps(example.get('edits', []), ensure_ascii=False)
    return textwrap.dedent(f"""
    ---
    source_smiles: \"{example.get('source', '')}\"

    [REASONING]
    {example.get('reasoning', '')}

    [EDITS]
    ```json
    {edits_str}
    ```
    """)


def create_user_prompt(smiles: str, few_shot_k: int) -> str:
    similar_examples = get_similar_examples(smiles, few_shot_k)

    examples_str = "[EXAMPLES OF HIGH-QUALITY SOLUTION]\n"
    for example in similar_examples:
        examples_str += format_example(example)

    mol = Chem.MolFromSmiles(smiles)
    if not mol:
        raise ValueError(f"Invalid SMILES: {smiles}")

    for idx, atom in enumerate(mol.GetAtoms()):
        atom.SetAtomMapNum(idx + 1)
    sml_mapped = Chem.MolToSmiles(mol)

    return f"""{examples_str}
[YOUR TASK]
Now, solve the following task. Remember to follow the output format exactly.

source_smiles: \"{sml_mapped}\"
"""


# ==============================================================================
# 3. Worker & Parsing Functions
# ==============================================================================
def _coerce_json_array(s: str):
    """
    Try to coerce common LLM JSON mistakes into valid JSON.
    Returns parsed object or raises.
    """
    s = s.strip()

    # Keep only the outermost JSON array
    l = s.find('[')
    r = s.rfind(']')
    if l != -1 and r != -1 and r > l:
        s = s[l:r+1]

    # Remove trailing commas before ] or }
    s = re.sub(r',\s*([\]}])', r'\1', s)

    # Replace single quotes with double quotes (best-effort)
    # This is imperfect but works for many LLM outputs.
    if "'" in s and '"' not in s:
        s = s.replace("'", '"')

    return json.loads(s)


def parse_llm_output(output: str) -> dict:
    try:
        reasoning_match = re.search(r"\[REASONING\]([\s\S]*?)\[EDITS\]", output, re.DOTALL)
        reasoning = reasoning_match.group(1).strip() if reasoning_match else ""

        edits_match = re.search(r"\[EDITS\]\s*```json\s*([\s\S]*?)\s*```", output, re.DOTALL)
        if not edits_match:
            raise ValueError("Parsing failed: [EDITS] JSON block not found.")

        edits_str = edits_match.group(1).strip()
        edits = _coerce_json_array(edits_str)

        if not isinstance(edits, list) or len(edits) == 0:
            raise ValueError("Parsing failed: edits is not a non-empty list.")

        return {"reasoning": reasoning, "edits": edits, "error": None}
    except Exception as e:
        return {"reasoning": None, "edits": None, "error": f"Parsing Error: {str(e)}"}



def worker_task(task_args):
    smiles, pass_id, model_name, system_prompt, few_shot_k, max_retries = task_args

    try:
        user_prompt = create_user_prompt(smiles, few_shot_k)
    except Exception as e:
        return {"smiles": smiles, "pass_id": pass_id, "status": False, "error": f"Prompt creation failed: {e}"}

    for attempt in range(max_retries):
        try:
            if 'gemini' in (model_name or '').lower():
                extra_kw = {"max_tokens": 8192, "timeout": 1200, "reasoning_effort": "high"}
            else:
                extra_kw = {"max_tokens": 8192, "timeout": 1200}

            response = litellm.completion(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                **extra_kw
            )

            raw_output = response.choices[0].message.content
            parsed_result = parse_llm_output(raw_output)

            if parsed_result["error"]:
                raise ValueError(parsed_result["error"])

            return {
                "smiles": smiles,
                "pass_id": pass_id,
                "status": True,
                "reasoning": parsed_result["reasoning"],
                "edits": parsed_result["edits"],
                "llm_raw_output": raw_output,
                "error": None
            }
        except Exception as e:
            logger.error(f"PID {os.getpid()}: Error on '{smiles}' (Pass {pass_id}, Attempt {attempt + 1}): {e}")
            if attempt == max_retries - 1:
                return {
                    "smiles": smiles,
                    "pass_id": pass_id,
                    "status": False,
                    "reasoning": None,
                    "edits": None,
                    "llm_raw_output": None,
                    "error": str(e)
                }
    return None


# ==============================================================================
# 4. Main Execution Logic
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Advanced Few-Shot Molecular Editing Inference Script (LiteLLM Version)")
    parser.add_argument('--input', type=str, default="../unsolved_4.json",
                        help='Path to JSON file containing molecules to process')
    parser.add_argument('--dataset', type=str, required=True, help='Dataset key to use in the input JSON file')
    parser.add_argument('--golden-examples', type=str, default="assets/reasoning.json",
                        help='Path to golden examples JSON file containing reasoning')
    parser.add_argument('--output', type=str, required=True, help='Path to output JSONL file (append mode)')
    parser.add_argument('--model', type=str, default='gemini/gemini-2.5-pro',
                        help='LiteLLM model name to use')
    parser.add_argument('--few-shot-k', type=int, default=1, help='Number of few-shot examples to select for each task')
    parser.add_argument('--pass-k', type=int, default=1, help='Number of inference passes to run in parallel for each molecule')
    parser.add_argument('--max-retries', type=int, default=3, help='Maximum number of retries per API call')
    parser.add_argument('--num-processes', type=int, default=36, help='Number of parallel processes to start')
    parser.add_argument('--target', type=str, default='', help='Specific target to process (for logging)')
    args = parser.parse_args()

    # IMPORTANT: set keys + load golden examples
    setup_globals(args.golden_examples, args.model)

    system_prompt = create_system_prompt()

    orig_dataset_path = '../legacy/genbench3D_molecules.json'
    if os.path.exists(orig_dataset_path):
        with open(orig_dataset_path, 'r') as f:
            orig_dataset = json.load(f)
    else:
        orig_dataset = {}
        logger.warning(f"Original dataset file {orig_dataset_path} not found, --target argument will not take effect.")

    try:
        if args.input.endswith('.json'):
            with open(args.input, 'r') as f:
                all_molecules = json.load(f)
            target_molecules = all_molecules[args.dataset]
            if len(args.target) > 0 and args.dataset in orig_dataset and args.target in orig_dataset[args.dataset]:
                target_molecules = [sml for sml in target_molecules if sml in orig_dataset[args.dataset][args.target]]
            logger.info(f"Loaded {len(target_molecules)} target molecules from dataset '{args.dataset}'.")
        elif args.input.endswith('.txt'):
            with open(args.input, 'r') as f:
                target_molecules = [line.strip() for line in f if line.strip()]
            logger.info(f"Loaded {len(target_molecules)} target molecules from text file.")
        else:
            raise ValueError("Input file must be .json or .txt")
    except Exception as e:
        logger.error(f"Failed to load target molecules from {args.input}: {e}")
        return

    completed_tasks = set()
    if os.path.exists(args.output):
        logger.info(f"Found existing output file {args.output}, checking completed tasks...")
        with open(args.output, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    if entry.get('status') is True:
                        completed_tasks.add((entry['smiles'], entry['pass_id']))
                except json.JSONDecodeError:
                    logger.warning(f"Found corrupted line in output file, skipped: {line.strip()}")
        logger.info(f"Found {len(completed_tasks)} successfully completed tasks.")

    all_possible_tasks = [(smiles, i) for smiles in target_molecules for i in range(args.pass_k)]
    tasks_to_run = [t for t in all_possible_tasks if t not in completed_tasks]

    if not tasks_to_run:
        logger.success("All tasks completed! No action needed.")
        return

    logger.info(f"Planning to run {len(tasks_to_run)} / {len(all_possible_tasks)} tasks.")

    final_tasks = [(s, p, args.model, system_prompt, args.few_shot_k, args.max_retries) for s, p in tasks_to_run]

    results_counter = 0

    # IMPORTANT: Avoid multiprocessing when num_processes <= 1
    if args.num_processes <= 1:
        with open(args.output, 'a', encoding='utf-8') as out_file, tqdm(total=len(final_tasks), desc="Running inference") as pbar:
            for t in final_tasks:
                result = worker_task(t)
                if result:
                    out_file.write(json.dumps(result, ensure_ascii=False) + '\n')
                    results_counter += 1
                    if results_counter % 50 == 0:
                        out_file.flush()
                pbar.update(1)
    else:
        with multiprocessing.Pool(processes=args.num_processes) as pool, open(args.output, 'a', encoding='utf-8') as out_file:
            with tqdm(total=len(final_tasks), desc="Running inference") as pbar:
                for result in pool.imap_unordered(worker_task, final_tasks):
                    if result:
                        out_file.write(json.dumps(result, ensure_ascii=False) + '\n')
                        results_counter += 1
                        if results_counter % 50 == 0:
                            out_file.flush()
                    pbar.update(1)

    logger.success(f"All tasks completed. Wrote {results_counter} new results to {args.output} in this run.")


if __name__ == "__main__":
    main()
