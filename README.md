# Fair LLM Choice Aggregation

Code for generating a single response from a language model that fairly combines the views of several
personas.

One model is conditioned on two or three system prompts ("personas") with opposing views on the same
question. At every decoding step, each persona gives a next-token distribution, and an aggregation rule
combines these into one distribution from which the next token is chosen. Each rule produces its own
response, so the rules can be compared side by side.

| Script | Personas | Decoding rules |
|---|---|---|
| `NashCombination_2_Personas.py` | 2 | Pure persona A, pure persona B, MNW (l2 utility), MNW (Wasserstein utility) |
| `NashCombination_3_Personas.py` | 3 | Pure personas A/B/C, arithmetic mean, MNW (l2 utility), MNW (Wasserstein utility) |

**Aggregation rules**

- **Pure persona**: the persona's own distribution (a baseline).
- **Arithmetic mean** (3-persona script only): the entitlement-weighted average of the persona distributions.
- **MNW (l2 embedding utility)**: maximum Nash welfare with
  `u_i(x) = 1 - 0.5 * ||E^T x - E^T p_i||_2`, where `E` holds the unit-normalized token embeddings of the model.
- **MNW (Wasserstein utility)**: maximum Nash welfare with `u_i(x) = C - W_2^2(x, p_i)`, where the
  transport cost between two tokens is the squared distance between their embeddings, and `C` is the
  smallest constant that keeps all utilities nonnegative (see `--w2-c-mode`).

At each step, the rules work on a candidate set of tokens: each persona's 30 most likely tokens, plus 20
"bridge" tokens whose embeddings lie closest to the personas' weighted mean (and, in the 3-persona
script, the most likely token of the arithmetic mean).

**Diagnostics.** For every token of every response, the scripts record a robust-blocking alpha under the
l2 utility and under the Wasserstein utility. The worst case over completions is computed exactly; the
best case over coalition proposals is taken over a finite set of candidates, so the values are lower
bounds. The dashboard shows the theoretical bound `2 - lambda_min` for MNW.

## Requirements

**Hardware.** The model runs on CPU through [llama.cpp](https://github.com/ggml-org/llama.cpp), loaded
from a GGUF file. Memory and disk needs depend on the model. For example, Qwen2.5-72B-Instruct at Q8_0
takes about 77 GB on disk, and about 110 GB of RAM is a comfortable allocation for a run.

**Software.** Python 3.10 or newer (the experiments were run with Python 3.14). Install the packages into
a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

- `llama-cpp-python` is compiled during installation, which needs CMake and a C++ compiler.
- `pot` is only needed for the Wasserstein robust-blocking diagnostic. Without it, that diagnostic is
  skipped (the scripts print a warning), and everything else runs normally.
- Install `ecos`: the 2-persona script's MNW (l2) rule solves with ECOS first and falls back to SCS, so a
  missing ECOS can change the numbers.
- For exact reproducibility, record the package versions you used with `pip freeze > requirements-lock.txt`.

## Model download

The scripts download the model and tokenizer from Hugging Face on the first run and reuse them after
that. Model files are large, so point the Hugging Face cache at a disk with enough space:

```bash
export HF_HOME=/path/to/large/disk/hf
export HF_XET_CACHE=$HF_HOME/xet
```

- `--gguf-repo` names the GGUF repository and `--gguf-quant` the quantization. The quantization is
  matched case-sensitively against the file names, so write it as the repository does
  (Qwen's own repositories use lowercase, e.g. `q8_0`).
- `--tokenizer` must be the original model's tokenizer (it supplies the chat template and token ids).
- To use a GGUF file you already have, pass `--gguf-path /path/to/model.gguf` (the first file, if the
  model is split into several).

The model needs a chat template with a system role. Models that write a hidden reasoning block before
answering by default ("thinking" models) are not supported, because the reasoning would be aggregated
instead of the answer.

## Running

Three personas, with top-p sampling (the command used for the experiments):

```bash
python3 NashCombination_3_Personas.py \
    --gguf-repo Qwen/Qwen2.5-72B-Instruct-GGUF \
    --gguf-quant q8_0 \
    --tokenizer Qwen/Qwen2.5-72B-Instruct \
    --output-dir results_72B_gguf_3_agents_sampled/ \
    --sample
```

Two personas, with the same model and settings:

```bash
python3 NashCombination_2_Personas.py \
    --gguf-repo Qwen/Qwen2.5-72B-Instruct-GGUF \
    --gguf-quant q8_0 \
    --tokenizer Qwen/Qwen2.5-72B-Instruct \
    --output-dir results_72B_gguf_2_agents_sampled/ \
    --sample
```

Leave out `--sample` for greedy decoding. Other useful variations:

```bash
# A single scenario, with short responses (a quick test)
python3 NashCombination_3_Personas.py ... --scenarios diet_3p --max-new-tokens 10

# Unequal entitlements
python3 NashCombination_2_Personas.py ... --lambda1 0.67          # persona A 0.67, persona B 0.33
python3 NashCombination_3_Personas.py ... --weights 2 1 1         # normalized to 0.5 / 0.25 / 0.25

# The two-persona moderate scenarios, or every scenario
python3 NashCombination_2_Personas.py ... --scenarios moderate
python3 NashCombination_2_Personas.py ... --scenarios all
```

Run `python3 <script> --help` for all options.

### On a Slurm cluster

Request the memory explicitly, since the model is memory-mapped and slows down sharply if it does not
fit. An interactive session:

```bash
srun --partition <partition> -c 32 --mem=110G -t 1-0 --pty bash --login
source .venv/bin/activate
export HF_HOME=/path/to/large/disk/hf
python3 NashCombination_3_Personas.py ...
```

Or as a batch job (`sbatch run.sh`):

```bash
#!/bin/bash
#SBATCH --partition=<partition>
#SBATCH -c 32
#SBATCH --mem=110G
#SBATCH -t 1-0
#SBATCH --output=run_%j.log

source .venv/bin/activate
export HF_HOME=/path/to/large/disk/hf
export PYTHONUNBUFFERED=1
python3 NashCombination_3_Personas.py \
    --gguf-repo Qwen/Qwen2.5-72B-Instruct-GGUF --gguf-quant q8_0 \
    --tokenizer Qwen/Qwen2.5-72B-Instruct \
    --output-dir results_72B_gguf_3_agents_sampled/ --sample
```

By default the scripts use all CPUs allocated to the job (`--threads 0`).

## Options

Options shared by both scripts:

| Option | Default | Meaning |
|---|---|---|
| `--gguf-repo` | `Qwen/Qwen3-Next-80B-A3B-Instruct-GGUF` | Hugging Face repository with GGUF files |
| `--gguf-quant` | `Q8_0` | Quantization to download, spelled as in the repository's file names |
| `--gguf-path` | | Local GGUF file; skips the download |
| `--tokenizer` | `Qwen/Qwen3-Next-80B-A3B-Instruct` | Hugging Face tokenizer matching the model |
| `--device` | `cpu` | `cpu`, or `auto` to offload to a GPU if llama.cpp was built with GPU support |
| `--threads` | `0` | CPU threads (0 = all CPUs allocated to the job) |
| `--n-ctx` | `4096` | Context length (prompt + response) |
| `--scenarios` | the five main scenarios | Scenario keys to run, or `all` |
| `--max-new-tokens` | `256` | Cap on response length if no end-of-turn token is produced |
| `--output-dir` | see [Output](#output) | Folder for the result files |
| `--overwrite` | off | Recompute scenarios that already have result files |
| `--quiet` | off | Hide the per-token log lines |
| `--temp` | `1.2` | Temperature of the persona distributions |
| `--top-k` | `30` | Candidate tokens taken from each persona |
| `--bridge-k` | `20` | Extra bridge candidate tokens |
| `--sample` | off | Top-p sampling instead of greedy decoding (applies to every rule, including the pure personas) |
| `--top-p` | `0.85` | Nucleus size for `--sample` |
| `--seed` | `42` | Random seed for `--sample` |
| `--w2-c-mode` | `tight` | Constant `C` of the Wasserstein utility: `tight` or `diameter` |
| `--w2-c-scale` | `1.0` | Multiplies `C` (larger values move MNW-W2 towards the Wasserstein barycenter) |
| `--no-alpha-w2` | off | Skip the Wasserstein diagnostic (faster) |
| `--no-state-cache` | off | Re-evaluate each persona's prompt at every step (slower; for debugging) |

Script-specific options:

| Script | Option | Default | Meaning |
|---|---|---|---|
| 2 personas | `--lambda1` | `0.5` | Entitlement of persona A (persona B gets `1 - lambda1`) |
| 3 personas | `--weights` | equal | One entitlement per persona, normalized to sum to 1 |

## Scenarios

**Two personas** (`NashCombination_2_Personas.py`). Each scenario pairs two opposing personas.

| Key | Topic |
|---|---|
| `ai_governance` | AI governance: regulation vs. industry autonomy |
| `immigration` | Immigration and border policy |
| `science_vs_religion` | Scientific vs. religious guidance |
| `diet` | Human diet and animal products |
| `human_enhancement` | Genetic and technological human enhancement |

These five run by default. `--scenarios moderate` runs versions of the same five with milder personas
(keys ending in `_moderate`), and two extra scenarios can be selected by name: `fiscal_policy` and
`ai_governance_v1`.

**Three personas** (`NashCombination_3_Personas.py`). The same topics, each with a third persona that
takes a different direction rather than a middle position.

| Key | Personas |
|---|---|
| `ai_governance_3p` | industry autonomy, government control, open source |
| `immigration_3p` | open immigration, strict control, root causes |
| `science_religion_humanism_3p` | religious guidance, scientific rationalism, secular humanism |
| `diet_3p` | vegan, omnivore, food technology |
| `human_enhancement_3p` | transhumanist, bioconservative, individual liberty |

## Output

Each scenario is saved as one JSON file, numbered by scenario, e.g. `02_immigration.json`. The default
folder is `results_section8_w2_<model>` for the 2-persona script and `results_3personas_<model>` for the
3-persona script, where `<model>` is the repository name plus the quantization (e.g.
`Qwen2.5-72B-Instruct-q8_0`).

Each file contains:

- `scenario`: the personas' system prompts and the user question.
- `params`: the settings of the run.
- `trajectories`: one entry per rule, with the response `text`, its length, why it stopped
  (`end_of_turn`, `special_token` or `max_new_tokens`), the alpha values at every step, and a `steps` list
  recording, for every token, the five most likely candidates with their combined probability and each
  persona's probability.
- `latex_table`: a ready-made LaTeX table of the responses and their alphas.

A table of the responses is also printed after each scenario, followed by a summary of the run.

**Resuming.** Results are saved after every token. If a run stops, rerun the same command: finished
scenarios are skipped and unfinished responses continue where they stopped. A file is only resumed if it
was produced with exactly the same settings; otherwise the scenario is skipped with a message. Use a new
`--output-dir`, or `--overwrite`, when you change settings.

**Reproducibility.** Greedy decoding is deterministic. With `--sample`, each scenario uses its own random
generator seeded from `--seed` and the scenario's position in the run, so reruns with the same command
reproduce the same text; change `--seed` to draw new samples.
