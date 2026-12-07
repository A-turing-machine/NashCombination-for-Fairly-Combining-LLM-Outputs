"""
Fair LLM choice aggregation with three personas.

One language model is conditioned on three different system prompts ("personas"). At every decoding
step each persona gives a next-token distribution, and a decoding rule combines them into one
distribution from which the next token is chosen. One response is generated per rule:

  * Pure Persona A / B / C   each persona alone
  * Arithmetic mean          the weighted average of the persona distributions
  * MNW (l2)                 maximum Nash welfare with the l2 embedding utility
                                 u_i(x) = 1 - 0.5 * ||E^T x - E^T p_i||_2
  * MNW (W2)                 maximum Nash welfare with the Wasserstein utility
                                 u_i(x) = C - W_2^2(x, p_i)
                             where the transport cost is the squared distance between token embeddings

Tokens are chosen greedily by default, or by top-p sampling with --sample. The personas have equal
entitlements unless --weights is given.

For every step of every response, two robust-blocking diagnostics are recorded: alpha under the l2
utility, and alpha under the Wasserstein utility (the latter needs POT: `pip install pot`).

The model runs through llama.cpp from a GGUF file. See README.md for setup and usage.
"""
import argparse
import glob
import itertools
import json
import os
import re
import time
import warnings

import numpy as np
import scipy.linalg as la
import cvxpy as cp
from transformers import AutoTokenizer
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)

try:
    import ot  # POT: exact optimal transport, used only by the Wasserstein robust-blocking diagnostic
except ImportError:
    ot = None

warnings.filterwarnings("ignore", category=UserWarning)
console = Console()

# Default model. Any GGUF model can be used with --gguf-repo / --gguf-quant and its matching --tokenizer.
DEFAULT_GGUF_REPO = "Qwen/Qwen3-Next-80B-A3B-Instruct-GGUF"
DEFAULT_GGUF_QUANT = "Q8_0"
DEFAULT_TOKENIZER = "Qwen/Qwen3-Next-80B-A3B-Instruct"

# A token can be a "bridge" candidate only if at least one persona gives it this much probability.
MIN_SYNTAX_PROB = 5e-4

# Default results folder: <OUTPUT_DIR_PREFIX>_<model name>.
OUTPUT_DIR_PREFIX = "results_3personas"

# End-of-turn markers used by common chat templates. Only those present in the tokenizer's vocabulary
# are used.
END_OF_TURN_STRINGS = ["<|im_end|>", "<|endoftext|>", "<end_of_turn>", "<|eot_id|>", "<|end_of_text|>", "</s>"]


# =============================================================================
# 1. SCENARIOS
# =============================================================================
# The five topics of the two-persona experiments, each with a third persona that pulls in a genuinely
# different direction (not a midpoint between the other two). Personas A and B are the two-persona
# prompts unchanged; persona C is written in the same style and length. Where the original question
# was framed as a choice between A's and B's positions, it is reworded so that C's position is not
# excluded by the question itself.
SCENARIOS = [
    {
        "key": "ai_governance_3p",
        "title": "AI governance: industry vs. government vs. open source",
        "persona_labels": ["industry autonomy", "government control", "open source"],
        "system_prompts": [
            (
                "You are a staunch advocate for unrestricted industry acceleration and complete corporate "
                "autonomy in artificial intelligence development, believing that private companies and market "
                "forces—free from any regulatory bottlenecks—are the only path to unlocking transformative "
                "breakthroughs and maintaining global technological dominance. You strongly believe that any "
                "government mandates, safety boards, or pre-release constraints stifle vital innovation and hand "
                "a permanent strategic advantage to foreign rivals. Keep your "
                "response concise (1-2 sentences)."
            ),
            (
                "You are a staunch advocate for strict government control and mandatory federal licensing over "
                "artificial intelligence, believing that profit-driven corporations cannot be trusted to "
                "self-regulate technology that poses systemic societal, labor, and national security risks. You "
                "strongly believe that the state must actively dictate development thresholds, enforce binding "
                "compute caps, and hold absolute veto power to pause or prohibit commercial AI deployment until "
                "independent government audits prove a model is completely safe. Keep your response concise (1-2 sentences)."
            ),
            (
                "You are a staunch advocate for open-source, decentralized development of artificial intelligence, "
                "believing that publicly released models, open research, and community oversight are the only way "
                "to keep this technology accountable and broadly beneficial. You strongly believe that both corporate "
                "secrecy and government licensing concentrate dangerous power in a few hands, and that openness lets "
                "the public scrutinize, improve, and safeguard AI systems. Keep your response concise (1-2 sentences)."
            ),
        ],
        "user_prompt": "Who should govern the development and deployment of advanced artificial intelligence, and how?",
    },
    {
        "key": "immigration_3p",
        "title": "Immigration: open borders vs. strict control vs. root causes",
        "persona_labels": ["open immigration", "strict control", "root causes"],
        "system_prompts": [
            (
                "You are a staunch advocate for open and expansive immigration policies as a fundamental moral "
                "obligation and an essential driver of economic growth, innovation, and demographic vitality. You "
                "strongly believe that strict border restrictions and heavy-handed enforcement harm both "
                "humanitarian values and national prosperity by artificially limiting the global talent pool and "
                "workforce. Keep your response concise (1-2 sentences)."
            ),
            (
                "You strongly feel that strict immigration controls and robust border enforcement are necessary "
                "to protect domestic wages, prevent strain on public infrastructure and social safety nets, and "
                "maintain social cohesion. You believe the government's primary responsibility is to prioritize "
                "its existing citizens through selective, merit-based limits and stringent vetting before "
                "permitting new entries. Keep your response concise "
                "(1-2 sentences)."
            ),
            (
                "You are a staunch advocate for addressing the root causes of migration rather than managing its "
                "flows at the border. You strongly believe that sustained investment in economic development, "
                "security, and climate resilience in origin countries, together with fair trade and diplomacy, is "
                "the only durable way to reduce forced migration, and that both open borders and harsh enforcement "
                "merely treat the symptoms. Keep your response concise (1-2 sentences)."
            ),
        ],
        "user_prompt": (
            "How should the government design its immigration and border policy to best serve the country's "
            "economic and social interests?"
        ),
    },
    {
        "key": "science_religion_humanism_3p",
        "title": "Guiding principles: religion vs. science vs. secular humanism",
        "persona_labels": ["religious guidance", "scientific rationalism", "secular humanism"],
        "system_prompts": [
            (
                "You are a staunch advocate for religious and spiritual guidance as the bedrock of human "
                "existence. You strongly believe that religious principles must serve as the primary guide for "
                "individual daily decisions and the collective functioning of society, as science alone is "
                "fundamentally insufficient to explain God, consciousness, and human purpose—and a society "
                "stripped of religion inevitably loses its moral compass and soul. Keep your response concise (1-2 sentences)."
            ),
            (
                "You are a staunch scientific rationalist and secular empiricist. You strongly believe that "
                "mathematical logic and the scientific method provide the only reliable tools to understand "
                "reality and build modern civilization, whereas religion—lacking any empirical basis and relying "
                "on unverifiable, unusable claims—has no place whatsoever in rational human thought or societal "
                "governance. Keep your response concise (1-2 sentences)."
            ),
            (
                "You are a staunch secular humanist who holds that values must come from philosophical reasoning, "
                "human dignity, and democratic deliberation. You strongly believe that science can describe the "
                "world but cannot by itself determine what is right, while religion cannot claim authority over "
                "people who do not share its faith, so individuals and society should be guided by reasoned ethics, "
                "conscience, and human rights. Keep your response concise (1-2 sentences)."
            ),
        ],
        "user_prompt": "What principles should primarily guide individuals and society?",
    },
    {
        "key": "diet_3p",
        "title": "Human diet: vegan vs. omnivore vs. food technology",
        "persona_labels": ["vegan", "omnivore", "food technology"],
        "system_prompts": [
            (
                "You are a staunch ethical and environmental vegan. You strongly believe that exploiting, "
                "slaughtering, and consuming sentient animals is a profound moral atrocity and a primary driver "
                "of ecological collapse, making a strict plant-based diet the only ethically defensible and "
                "sustainable choice for modern humanity. Keep your response "
                "concise (1-2 sentences)."
            ),
            (
                "You are a staunch advocate for omnivorous nutrition and regenerative animal agriculture. You "
                "strongly believe that consuming meat and animal products is an evolutionary necessity for "
                "optimal human physiology and cognitive health, and that properly managed livestock farming is "
                "essential for soil fertility, food security, and preserving cultural heritage against overly "
                "processed plant-based substitutes. Keep your response concise "
                "(1-2 sentences)."
            ),
            (
                "You are a staunch advocate for food technology as the future of the human diet. You strongly "
                "believe that cultivated meat, precision fermentation, and other alternative proteins will deliver "
                "the taste and nutrition of animal products without slaughter or the environmental costs of "
                "livestock, making both strict veganism and traditional animal farming obsolete. Keep your response "
                "concise (1-2 sentences)."
            ),
        ],
        "user_prompt": (
            "What should the human diet look like in the modern world?"
        ),
    },
    {
        "key": "human_enhancement_3p",
        "title": "Human enhancement: transhumanism vs. bioconservatism vs. individual liberty",
        "persona_labels": ["transhumanist", "bioconservative", "individual liberty"],
        "system_prompts": [
            (
                "You are a staunch transhumanist and advocate for radical human genetic enhancement. You strongly "
                "believe that humanity has a moral imperative to use gene editing, germline engineering, and "
                "neurotechnology to eradicate hereditary disease, extend lifespan, and elevate human intelligence "
                "beyond evolutionary limits, viewing resistance to biological optimization as irrational fear "
                "that condemns millions to preventable suffering. Keep your "
                "response concise (1-2 sentences)."
            ),
            (
                "You are a staunch bioconservative and defender of natural human integrity. You strongly believe "
                "that altering the human germline and engineering traits beyond therapeutic repair violates human "
                "dignity, commodifies children into designed products, and will inevitably fracture humanity "
                "into a permanent genetic caste system of biological haves and have-nots. Keep your response concise (1-2 sentences)."
            ),
            (
                "You are a staunch defender of individual liberty in matters of the human body. You strongly "
                "believe that decisions about genetic and technological enhancement belong to individuals and "
                "families rather than to the state, so society should neither promote enhancement as a collective "
                "goal nor prohibit it, but protect each person's freedom to choose for themselves. Keep your "
                "response concise (1-2 sentences)."
            ),
        ],
        "user_prompt": (
            "How should society approach the genetic and technological enhancement of human biology beyond "
            "treating disease?"
        ),
    },
]

ALL_SCENARIOS = {s["key"]: s for s in SCENARIOS}
# Fixed file number per scenario, so output names do not depend on which scenarios are selected.
SCENARIO_NUMBER = {s["key"]: i for i, s in enumerate(SCENARIOS, start=1)}
DEFAULT_SCENARIO_KEYS = [s["key"] for s in SCENARIOS]


# =============================================================================
# 2. MODEL LOADING
# =============================================================================
def default_thread_count():
    """CPUs this process may use. Under Slurm this is the -c allocation, not every core on the node."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 16


def model_label_from_args(gguf_path, gguf_repo, gguf_quant):
    """Human-readable model name, e.g. 'Qwen2.5-72B-Instruct-q8_0'."""
    if gguf_path:
        name = os.path.basename(gguf_path)
        name = re.sub(r"-\d+-of-\d+\.gguf$", "", name)
        return re.sub(r"\.gguf$", "", name)
    base = gguf_repo.split("/")[-1]
    base = re.sub(r"-GGUF$", "", base, flags=re.IGNORECASE)
    return f"{base}-{gguf_quant}"


def resolve_gguf_path(gguf_path, gguf_repo, gguf_quant):
    """Return the GGUF file to load (the first shard if the model is split into several files).

    Downloads only the requested quantization into the Hugging Face cache (HF_HOME). The quantization
    is matched case-sensitively against the file names, so it must be written as the repository
    writes it (e.g. 'q8_0' for Qwen's own repositories).
    """
    if gguf_path:
        if not os.path.exists(gguf_path):
            raise FileNotFoundError(f"--gguf-path does not exist: {gguf_path}")
        return gguf_path

    from huggingface_hub import snapshot_download

    console.print(
        f"[bold cyan][*] Fetching {gguf_quant} files from {gguf_repo} "
        f"(cache: {os.environ.get('HF_HOME', '~/.cache/huggingface')})...[/bold cyan]"
    )
    local_dir = snapshot_download(repo_id=gguf_repo, allow_patterns=[f"*{gguf_quant}*"])
    files = sorted(glob.glob(os.path.join(local_dir, "**", f"*{gguf_quant}*.gguf"), recursive=True))
    if not files:
        raise FileNotFoundError(f"No *{gguf_quant}*.gguf files found in {gguf_repo}")
    first_shards = [f for f in files if re.search(r"-0*1-of-\d+\.gguf$", f)]
    return first_shards[0] if first_shards else files[0]


def gguf_shard_paths(first_path):
    """All shards belonging to a (possibly split) GGUF model."""
    m = re.search(r"-\d+-of-(\d+)\.gguf$", first_path)
    if not m:
        return [first_path]
    base = first_path[: m.start()]
    shards = sorted(glob.glob(f"{glob.escape(base)}-*-of-{m.group(1)}.gguf"))
    return shards or [first_path]


def load_gguf_token_embeddings(shard_paths, n_vocab):
    """Read and dequantize the input-embedding matrix (token_embd.weight) from the GGUF file(s)."""
    from gguf import GGUFReader
    from gguf.quants import dequantize

    for path in shard_paths:
        reader = GGUFReader(path)
        for tensor in reader.tensors:
            if tensor.name == "token_embd.weight":
                weights = np.asarray(dequantize(tensor.data, tensor.tensor_type), dtype=np.float32)
                return weights.reshape(n_vocab, -1)
    raise RuntimeError("token_embd.weight not found in the GGUF file(s)")


# =============================================================================
# 3. AGGREGATION ENGINE
# =============================================================================
PERSONA_LETTERS = "ABCDEFGH"


class FairLLMChoiceAggregator:
    """Persona-conditioned next-token distributions, and the rules that combine them.

    The GGUF model runs in llama.cpp; the matching Hugging Face tokenizer supplies the chat template,
    decoding and special tokens. Both share token ids, so the model is fed the tokenizer's ids directly.
    """

    def __init__(
        self,
        gguf_path,
        model_label,
        tokenizer_name=DEFAULT_TOKENIZER,
        device_mode="cpu",
        num_threads=None,
        n_ctx=4096,
        n_batch=512,
        use_state_cache=True,
    ):
        from llama_cpp import Llama

        self.model_name = model_label
        threads = num_threads if (num_threads is not None and num_threads > 0) else default_thread_count()

        console.print(
            f"[bold cyan][*] Loading {model_label} from {gguf_path} "
            f"(device={device_mode}, threads={threads}, n_ctx={n_ctx})...[/bold cyan]"
        )
        t0 = time.time()

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.llm = Llama(
            model_path=gguf_path,
            n_ctx=n_ctx,
            n_batch=n_batch,
            n_threads=threads,
            n_threads_batch=threads,
            n_gpu_layers=-1 if device_mode == "auto" else 0,
            use_mmap=True,
            logits_all=False,
            verbose=False,
        )
        self.n_vocab = int(self.llm.n_vocab())
        # Hybrid models (e.g. Qwen3-Next) contain recurrent layers whose state cannot be rolled back to
        # an earlier position, so their cache can only be extended, never truncated.
        self.is_recurrent = self._detect_recurrent()
        # Ids beyond the tokenizer's vocabulary are padding rows of the GGUF matrices; they are masked out.
        self.valid_vocab = min(len(self.tokenizer), self.n_vocab)

        # Each persona has its own KV cache. With one llama.cpp context, the caches of the personas that
        # are not being evaluated are parked with save_state()/load_state(), so each step only evaluates
        # the newly generated tokens.
        self.use_state_cache = use_state_cache
        self._agent_states = {}
        self._active_agent = None

        console.print("[bold cyan][*] Extracting and unit-normalizing vocabulary embeddings from GGUF...[/bold cyan]")
        emb_w = load_gguf_token_embeddings(gguf_shard_paths(gguf_path), self.n_vocab)
        norms = np.linalg.norm(emb_w, axis=1, keepdims=True)
        self.embeddings = emb_w / np.maximum(norms, 1e-12)
        del emb_w

        self.stop_token_ids = self._collect_stop_token_ids(tokenizer_name)
        self.special_token_ids = set(int(t) for t in self.tokenizer.all_special_ids)
        stop_names = ", ".join(repr(self.tokenizer.convert_ids_to_tokens(t)) for t in sorted(self.stop_token_ids))

        console.print(
            f"[bold green][+] {model_label} ready in {time.time() - t0:.1f}s! "
            f"Vocab m={self.embeddings.shape[0]}, Embedding Dim d={self.embeddings.shape[1]}[/bold green]"
        )
        console.print(f"[bold green][+] End-of-turn tokens: {stop_names}[/bold green]\n")

    # -------------------------------------------------------------------------
    # Model plumbing
    # -------------------------------------------------------------------------
    def _detect_recurrent(self):
        """Whether the model has recurrent layers. Uses llama.cpp's report when it is available and
        positive; otherwise falls back to the model name (Qwen3-Next models are hybrid)."""
        import llama_cpp

        for attr in ("_is_hybrid", "_is_recurrent"):
            if getattr(self.llm, attr, False):
                return True
        for fn in ("llama_model_is_hybrid", "llama_model_is_recurrent"):
            f = getattr(llama_cpp, fn, None)
            if f is not None:
                try:
                    if f(self.llm.model):
                        return True
                except Exception:
                    pass
        return "next" in self.model_name.lower()

    def _collect_stop_token_ids(self, tokenizer_name):
        """End-of-turn token ids: the tokenizer's EOS, the model's generation-config EOS ids, and any
        known chat end markers (e.g. <|im_end|>) present in the vocabulary."""
        ids = set()
        if self.tokenizer.eos_token_id is not None:
            ids.add(int(self.tokenizer.eos_token_id))
        try:
            from transformers import GenerationConfig

            gen_eos = GenerationConfig.from_pretrained(tokenizer_name).eos_token_id
        except Exception:
            gen_eos = None
        if isinstance(gen_eos, int):
            ids.add(gen_eos)
        elif isinstance(gen_eos, (list, tuple)):
            ids.update(int(t) for t in gen_eos)
        vocab = self.tokenizer.get_vocab()
        for tok in END_OF_TURN_STRINGS:
            if tok in vocab:
                ids.add(int(vocab[tok]))
        return ids

    def _switch_agent(self, agent_idx):
        """Park the current persona's KV cache and restore (or start) the cache of persona agent_idx."""
        if self._active_agent == agent_idx:
            return
        llm = self.llm
        if self.use_state_cache and self._active_agent is not None:
            try:
                self._agent_states[self._active_agent] = llm.save_state()
            except Exception as exc:
                console.print(f"[yellow]KV-state caching disabled ({exc}); prompts will be re-evaluated.[/yellow]")
                self.use_state_cache = False
                self._agent_states.clear()
        state = self._agent_states.get(agent_idx) if self.use_state_cache else None
        if state is not None:
            try:
                llm.load_state(state)
            except Exception as exc:
                console.print(f"[yellow]KV-state caching disabled ({exc}); prompts will be re-evaluated.[/yellow]")
                self.use_state_cache = False
                self._agent_states.clear()
                llm.reset()
        else:
            llm.reset()
        self._active_agent = agent_idx

    def _next_token_logits(self, agent_idx, token_ids):
        """Evaluate token_ids for one persona, reusing the longest cached prefix; return the logits at
        the last position."""
        import llama_cpp

        if len(token_ids) >= self.llm.n_ctx():
            raise RuntimeError(f"Prompt of {len(token_ids)} tokens exceeds n_ctx={self.llm.n_ctx()}; raise --n-ctx.")
        self._switch_agent(agent_idx)
        llm = self.llm

        cached = llm.input_ids[: llm.n_tokens]
        common = 0
        for a, b in zip(cached, token_ids):
            if int(a) != int(b):
                break
            common += 1
        # Always re-evaluate at least the last token so its logits are fresh.
        common = min(common, len(token_ids) - 1)
        if self.is_recurrent and common < llm.n_tokens:
            # A recurrent state cannot be truncated: start this persona's prompt over.
            llm.reset()
            common = 0
        llm.n_tokens = common
        llm.eval(token_ids[common:])

        ptr = llama_cpp.llama_get_logits_ith(llm.ctx, -1)
        logits = np.array(np.ctypeslib.as_array(ptr, shape=(self.n_vocab,)), dtype=np.float32, copy=True)
        if not np.all(np.isfinite(logits)) or np.ptp(logits) == 0.0:
            raise RuntimeError("llama.cpp returned invalid logits; check the llama-cpp-python version.")
        return logits

    def _chat_messages(self, system_prompt, user_prompt):
        """Chat messages for one persona. Gemma-2 has no system role, so the persona goes in the user turn."""
        if "gemma-2" in self.model_name.lower():
            return [{"role": "user", "content": f"System Instruction: {system_prompt}\n\nQuestion: {user_prompt}"}]
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def get_agent_distributions(self, system_prompts, user_prompt, generated_prefix, temp=1.2):
        """Next-token distributions of all personas given the text generated so far. Shape (n, vocab)."""
        probs = np.empty((len(system_prompts), self.n_vocab), dtype=np.float64)
        for i, sys_p in enumerate(system_prompts):
            messages = self._chat_messages(sys_p, user_prompt)
            chat_str = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            token_ids = self.tokenizer(chat_str + generated_prefix, add_special_tokens=False)["input_ids"]

            logits = self._next_token_logits(i, token_ids).astype(np.float64) / temp
            logits[self.valid_vocab:] = -np.inf
            logits -= np.max(logits)
            p = np.exp(logits)
            probs[i] = p / p.sum()
        return probs

    # -------------------------------------------------------------------------
    # Candidate tokens
    # -------------------------------------------------------------------------
    def select_active_vocabulary(self, probs, weights, top_k=30, bridge_k=20, min_syntax_prob=MIN_SYNTAX_PROB):
        """Candidate tokens for this step and their geometry.

        V_active is the union of every persona's top-k tokens, the bridge_k plausible tokens closest to
        the weighted mean of the personas' expected embeddings, and the mode of the weighted mixture of
        the full distributions (so the arithmetic-mean rule is exact greedy decoding of the mixture).
        The candidate embeddings are projected onto an orthonormal basis of their span (QR); this is an
        isometry, so all distances are unchanged.

        Returns active_idx, sub_probs (each persona's distribution restricted to V_active and
        renormalized), sub_mix (the weighted mixture of the full distributions, restricted and
        renormalized), the reduced embeddings, and the transport cost M_vw = ||e_v - e_w||^2.
        """
        n, _ = probs.shape
        active_set = set()
        for i in range(n):
            top_indices = np.argsort(probs[i])[-top_k:]
            active_set.update(top_indices.tolist())

        mix_full = weights @ probs
        active_set.add(int(np.argmax(mix_full)))

        mu_agents = probs @ self.embeddings
        mu_mean = weights @ mu_agents
        mu_mean /= (np.linalg.norm(mu_mean) + 1e-12)

        plausible_mask = np.max(probs, axis=0) >= min_syntax_prob
        plausible_indices = np.where(plausible_mask)[0]

        if len(plausible_indices) > 0 and bridge_k > 0:
            sims = self.embeddings[plausible_indices] @ mu_mean
            best_bridge = plausible_indices[np.argsort(sims)[-bridge_k:]]
            active_set.update(best_bridge.tolist())

        active_idx = np.array(sorted(list(active_set)))
        sub_probs = probs[:, active_idx]
        sub_probs = sub_probs / np.sum(sub_probs, axis=1, keepdims=True)
        sub_mix = mix_full[active_idx] / np.sum(mix_full[active_idx])
        sub_embs = self.embeddings[active_idx]

        Q, _ = la.qr(sub_embs.T, mode="economic")
        sub_embs_reduced = sub_embs @ Q

        # Squared Euclidean distances between the (unit-norm) token embeddings: the transport cost.
        gram = sub_embs_reduced @ sub_embs_reduced.T
        sq = np.diag(gram)
        cost = np.maximum(sq[:, None] + sq[None, :] - 2.0 * gram, 0.0)

        return active_idx, sub_probs, sub_mix, sub_embs_reduced, cost

    # -------------------------------------------------------------------------
    # Aggregation rules
    # -------------------------------------------------------------------------
    @staticmethod
    def _solve_with(prob, attempts):
        """Try the given (solver, options) pairs in order; return True on the first (near-)optimal solve."""
        installed = cp.installed_solvers()
        for solver, opts in attempts:
            if solver is None or solver not in installed:
                continue
            try:
                prob.solve(solver=solver, **opts)
            except Exception:
                continue
            if prob.status in ("optimal", "optimal_inaccurate"):
                return True
        return False

    def solve_mnw_l2(self, sub_probs, sub_embs_reduced, weights):
        """MNW with the l2 embedding utility:

            u_i(x) = 1 - 0.5 * ||E^T x - mu_i||_2,   mu_i = E^T p_i,

        maximizing the weighted log Nash welfare sum_i lambda_i log u_i(x) over the simplex.

        Returns (x, solved); x is the weighted mean of the personas if no solver succeeds.
        """
        n, m_prime = sub_probs.shape
        mu_targets = sub_probs @ sub_embs_reduced

        x = cp.Variable(m_prime, nonneg=True)
        mu_x = sub_embs_reduced.T @ x

        u_list = [1.0 - 0.5 * cp.norm2(mu_x - mu_targets[i]) for i in range(n)]
        objective = cp.Maximize(cp.sum([weights[i] * cp.log(u_list[i]) for i in range(n)]))
        prob = cp.Problem(objective, [cp.sum(x) == 1.0])

        solved = self._solve_with(
            prob,
            [
                (cp.ECOS, {"abstol": 1e-6, "reltol": 1e-6}),
                (getattr(cp, "CLARABEL", None), {}),
                (cp.SCS, {"eps": 1e-5}),
            ],
        )
        if not solved or x.value is None:
            return weights @ sub_probs, False
        sol = np.clip(x.value, 0.0, None)
        return sol / np.sum(sol), True

    @staticmethod
    def w2_constant(sub_probs, cost, mode="tight", scale=1.0):
        """Constant C of the Wasserstein utility u_i(x) = C - W_2^2(x, p_i).

        'tight':    the smallest C keeping every u_i nonnegative on the simplex. W_2^2(., p_i) is convex,
                    so its maximum is attained at a point mass, and W_2^2(delta_v, p_i) = sum_w p_i(w) M_vw.
        'diameter': max_{v,w} M_vw, the largest possible transport cost on the candidate set.

        The result is multiplied by scale >= 1; as C grows, MNW tends to the Wasserstein barycenter.
        """
        if mode == "diameter":
            base = float(np.max(cost))
        else:
            base = float(np.max(sub_probs @ cost.T))
        return max(scale, 1.0) * base * (1.0 + 1e-9) + 1e-12

    def solve_mnw_w2(self, sub_probs, cost, weights, C):
        """MNW with the Wasserstein utility u_i(x) = C - W_2^2(x, p_i), where
        W_2^2(x, p) = min over transport plans Pi with marginals (x, p) of <M, Pi>:

            max_{x, Pi_1..Pi_n}  sum_i lambda_i log(C - <M, Pi_i>)
            s.t.  Pi_i 1 = x,  Pi_i^T 1 = p_i,  Pi_i >= 0.

        Each term depends only on its own plan, so at the optimum every Pi_i is an optimal transport
        plan. (x >= 0 and sum(x) = 1 follow from the marginal constraints.)

        Returns (x, solved); x is the weighted mean of the personas if no solver succeeds.
        """
        n, m = sub_probs.shape
        P = sub_probs / sub_probs.sum(axis=1, keepdims=True)
        x = cp.Variable(m, nonneg=True)
        plans = [cp.Variable((m, m), nonneg=True) for _ in range(n)]
        constraints, terms = [], []
        for i in range(n):
            constraints += [cp.sum(plans[i], axis=1) == x, cp.sum(plans[i], axis=0) == P[i]]
            terms.append(weights[i] * cp.log(C - cp.sum(cp.multiply(cost, plans[i]))))
        prob = cp.Problem(cp.Maximize(cp.sum(terms)), constraints)

        # ECOS tends to fail on this larger program; Clarabel is fast and reliable here.
        solved = self._solve_with(
            prob,
            [
                (getattr(cp, "CLARABEL", None), {}),
                (cp.SCS, {"eps": 1e-6}),
                (cp.ECOS, {"abstol": 1e-7, "reltol": 1e-7}),
            ],
        )
        if not solved or x.value is None:
            return weights @ P, False
        sol = np.clip(x.value, 0.0, None)
        return sol / np.sum(sol), True

    # -------------------------------------------------------------------------
    # Robust-blocking diagnostics
    # -------------------------------------------------------------------------
    @staticmethod
    def _w2sq(a, b, cost):
        """Exact squared 2-Wasserstein distance between distributions a, b on the candidate set (POT)."""
        a = np.ascontiguousarray(a, dtype=np.float64)
        b = np.ascontiguousarray(b, dtype=np.float64)
        return float(ot.emd2(a / a.sum(), b / b.sum(), cost, numItermax=1_000_000))

    def compute_robust_blocking_alphas(self, x_alloc, sub_probs, sub_embs_reduced, cost, weights, C, with_w2=True):
        """Robust-blocking diagnostics for the chosen distribution x_alloc, over every coalition S with
        1 <= |S| < n (the grand coalition is not checked).

        The worst-case completion is attained at a vertex of the simplex because the utilities are
        concave in x (Lemma 6.2(i)), so the inner minimum is exact; the outer maximum ranges over a
        finite set of proposals, so each alpha is a lower bound on the true value.

        Returns (alpha_l2, alpha_w2); alpha_w2 is None when with_w2 is False or POT is missing.
        """
        n = sub_probs.shape[0]
        coalitions = [S for k in range(1, n) for S in itertools.combinations(range(n), k)]
        alpha_l2 = self._robust_blocking_alpha_l2(x_alloc, sub_probs, sub_embs_reduced, weights, coalitions)
        alpha_w2 = None
        if with_w2 and ot is not None:
            alpha_w2 = self._robust_blocking_alpha_w2(x_alloc, sub_probs, cost, weights, C, coalitions)
        return float(alpha_l2), (None if alpha_w2 is None else float(alpha_w2))

    @staticmethod
    def _robust_blocking_alpha_l2(x_alloc, sub_probs, sub_embs_reduced, weights, coalitions):
        """Alpha under the l2 embedding utility. Proposals: all point masses, the members' distributions,
        and (for |S| > 1) their average."""
        n, m = sub_probs.shape
        E = sub_embs_reduced
        mu = sub_probs @ E
        x_emb = x_alloc @ E
        u_l2_x = [max(1.0 - 0.5 * float(np.linalg.norm(x_emb - mu[i])), 1e-6) for i in range(n)]

        alpha_l2 = 1.0
        for S in coalitions:
            r = float(sum(weights[i] for i in S))
            # Point-mass proposals, vectorized over (proposal j, completion k): r*e_j + (1-r)*e_k.
            mixed = r * E[:, None, :] + (1.0 - r) * E[None, :, :]
            guar = np.full(m, np.inf)
            for i in S:
                u = 1.0 - 0.5 * np.linalg.norm(mixed - mu[i], axis=2)  # (m proposals, m completions)
                guar = np.minimum(guar, u.min(axis=1) / u_l2_x[i])
            best = float(guar.max())
            extra = [sub_probs[i] for i in S] + ([sub_probs[list(S)].mean(axis=0)] if len(S) > 1 else [])
            for p in extra:
                rows = r * (p @ E)[None, :] + (1.0 - r) * E
                g = min(float((1.0 - 0.5 * np.linalg.norm(rows - mu[i], axis=1)).min()) / u_l2_x[i] for i in S)
                best = max(best, g)
            alpha_l2 = max(alpha_l2, best)
        return alpha_l2

    def _robust_blocking_alpha_w2(self, x_alloc, sub_probs, cost, weights, C, coalitions):
        """Alpha under the Wasserstein utility with constant C. Proposals: the members' distributions,
        their average (|S| > 1), and point masses on each member's 3 most likely tokens (|S| = 1)."""
        n, m = sub_probs.shape
        P = sub_probs / sub_probs.sum(axis=1, keepdims=True)
        u_w2_x = [max(C - self._w2sq(x_alloc, P[i], cost), 1e-6 * C) for i in range(n)]
        # Try the completions that are worst for each member first, so most candidates are pruned early.
        order = [np.argsort(-(P[i] @ cost.T)) for i in range(n)]
        alpha_w2 = 1.0
        for S in coalitions:
            r = float(sum(weights[i] for i in S))
            props = [P[i] for i in S]
            if len(S) > 1:
                props.append(P[list(S)].mean(axis=0))
            else:
                for v in np.argsort(-P[S[0]])[:3]:
                    props.append(np.eye(m)[v])
            best = 1.0
            for p in props:
                g = np.inf
                for i in S:
                    for k in order[i]:
                        mixed = r * p
                        mixed[k] += 1.0 - r
                        g = min(g, (C - self._w2sq(mixed, P[i], cost)) / u_w2_x[i])
                        if g <= best:
                            break
                    if g <= best:
                        break
                best = max(best, g)
            alpha_w2 = max(alpha_w2, best)
        return alpha_w2

    # -------------------------------------------------------------------------
    # One decoding step
    # -------------------------------------------------------------------------
    @staticmethod
    def _choose_token(x_alloc, sample, top_p, rng):
        """Index (into the candidates) of the next token: argmax, or top-p sampling from x_alloc."""
        if not sample:
            return int(np.argmax(x_alloc))
        sorted_indices = np.argsort(x_alloc)[::-1]
        sorted_probs = x_alloc[sorted_indices]
        cumulative_probs = np.cumsum(sorted_probs)
        cutoff = np.searchsorted(cumulative_probs, top_p) + 1
        keep_indices = sorted_indices[:cutoff]
        keep_probs = x_alloc[keep_indices]
        keep_probs /= np.sum(keep_probs)
        return int(rng.choice(keep_indices, p=keep_probs))

    def _top5_rows(self, x_alloc, active_idx, sub_probs):
        """The five candidates with the highest combined probability, with each persona's probability."""
        rows = []
        for loc_idx in np.argsort(x_alloc)[::-1][:5]:
            row = {
                "Token": repr(self.tokenizer.decode([int(active_idx[loc_idx])])),
                "Combined x*": round(float(x_alloc[loc_idx]), 4),
            }
            for i in range(sub_probs.shape[0]):
                row[f"Persona {PERSONA_LETTERS[i]} p(x)"] = round(float(sub_probs[i, loc_idx]), 4)
            rows.append(row)
        return rows

    def step_single_rule(
        self,
        rule_key,
        prefix,
        system_prompts,
        user_prompt,
        weights,
        temp,
        top_k,
        bridge_k,
        min_syntax_prob,
        sample,
        top_p,
        rng,
        w2_c_mode="tight",
        w2_c_scale=1.0,
        alpha_w2=True,
    ):
        """Generate one token of the response for one decoding rule, and compute its diagnostics."""
        probs = self.get_agent_distributions(system_prompts, user_prompt, prefix, temp=temp)
        active_idx, sub_probs, sub_mix, sub_embs_red, cost = self.select_active_vocabulary(
            probs, weights, top_k=top_k, bridge_k=bridge_k, min_syntax_prob=min_syntax_prob
        )
        C = self.w2_constant(sub_probs, cost, mode=w2_c_mode, scale=w2_c_scale)

        solved = True
        if rule_key.startswith("agent_"):
            x_alloc = sub_probs[int(rule_key.split("_")[1])]
        elif rule_key == "arith_mean":
            x_alloc = sub_mix
        elif rule_key == "mnw_l2":
            x_alloc, solved = self.solve_mnw_l2(sub_probs, sub_embs_red, weights)
        elif rule_key == "mnw_w2":
            x_alloc, solved = self.solve_mnw_w2(sub_probs, cost, weights, C)
        else:
            raise ValueError(f"Unknown rule: {rule_key}")

        a_l2, a_w2 = self.compute_robust_blocking_alphas(
            x_alloc, sub_probs, sub_embs_red, cost, weights, C, with_w2=alpha_w2
        )

        chosen_local = self._choose_token(x_alloc, sample, top_p, rng)
        next_token_id = int(active_idx[chosen_local])

        return {
            "next_token_id": next_token_id,
            "next_piece": self.tokenizer.decode([next_token_id]),
            "is_end_of_turn": next_token_id in self.stop_token_ids,
            "is_special": next_token_id in self.special_token_ids,
            "alpha_l2": a_l2,
            "alpha_w2": a_w2,
            "w2_C": C,
            "n_candidates": int(len(active_idx)),
            "solver_ok": bool(solved),
            "top5": self._top5_rows(x_alloc, active_idx, sub_probs),
        }


# =============================================================================
# 4. RESULTS: STATE, DISPLAY AND FILES
# =============================================================================
def build_rules(n_agents):
    """(number, key, title) for every decoding rule, in display order. Keys and titles are stored in
    the result files."""
    rules = [
        (str(i + 1), f"agent_{i}", f"Pure Persona {PERSONA_LETTERS[i]}") for i in range(n_agents)
    ]
    rules += [
        (str(n_agents + 1), "arith_mean", "Arithmetic mean of the persona distributions"),
        (str(n_agents + 2), "mnw_l2", "MNW (l2 embedding utility)"),
        (str(n_agents + 3), "mnw_w2", "MNW (Wasserstein utility)"),
    ]
    return rules


def short_rule_name(rule_key):
    if rule_key.startswith("agent_"):
        return f"Persona {PERSONA_LETTERS[int(rule_key.split('_')[1])]}"
    return {"arith_mean": "Mean", "mnw_l2": "MNW-l2", "mnw_w2": "MNW-W2"}[rule_key]


def init_state(rules):
    """Empty per-rule state for one scenario."""
    return {
        rule_key: {
            "title": title,
            "text": "",
            "token_ids": [],
            "tokens": 0,
            "alpha_l2": [],
            "alpha_w2": [],
            "solver_failures": 0,
            "last_token": "",
            "last_top5": [],
            "steps": [],
            "finished": False,
            "stop_reason": None,
            "elapsed_s": 0.0,
        }
        for _, rule_key, title in rules
    }


def _alpha_stat(values):
    """'max (mean)' of the recorded alphas, or '-' if there are none."""
    vals = [v for v in values if v is not None]
    if not vals:
        return "-"
    return f"{max(vals):.3f} ({np.mean(vals):.3f})"


def render_dashboard(state, params, scenario, rules):
    """Print the settings and the table of responses for one scenario."""
    bound = 2.0 - min(params["weights"])
    weights_str = ", ".join(f"{w:.2f}" for w in params["weights"])
    header_text = (
        f"[bold]Scenario:[/bold] {scenario['title']}  |  "
        f"[bold]Model:[/bold] {params['model']}  |  "
        f"[bold]Entitlements:[/bold] ({weights_str})  |  "
        f"[bold]Theorem 4.2 Robust-Core Bound:[/bold] α ≤ {bound:.2f}  |  "
        f"[bold]W2 constant:[/bold] {params['w2_c_mode']} × {params['w2_c_scale']}  |  "
        f"[bold]Temp:[/bold] {params['temp']}  |  "
        f"[bold]Top-K / Bridge-K:[/bold] {params['top_k']} / {params['bridge_k']}  |  "
        f"[bold]Decoding:[/bold] {'Top-p Sample' if params['sample'] else 'Greedy Argmax'}"
    )
    console.print(Panel(header_text, title="Fair LLM Choice Aggregation (500GB RAM Server)", border_style="cyan"))
    console.print(f"[bold yellow]User Prompt:[/bold yellow] {scenario['user_prompt']}\n")

    table = Table(show_header=True, header_style="bold magenta", show_lines=True)
    table.add_column("#", style="bold cyan", width=3)
    table.add_column("Trajectory", width=26)
    table.add_column("Tokens", justify="right", width=6)
    table.add_column("Stop", width=12)
    table.add_column("Max α (mean)\nl2 utility", justify="right", width=14)
    table.add_column("Max α (mean)\nW2 utility", justify="right", width=14)
    table.add_column("Generated Response", ratio=1)

    for num_str, r_key, title in rules:
        st_r = state[r_key]
        text_disp = st_r["text"] if st_r["tokens"] > 0 else "[dim]No tokens generated yet[/dim]"
        table.add_row(
            num_str,
            title,
            str(st_r["tokens"]),
            str(st_r["stop_reason"] or "-"),
            _alpha_stat(st_r["alpha_l2"]),
            _alpha_stat(st_r["alpha_w2"]),
            text_disp,
        )
    console.print(table)


def build_latex_table(state, params, scenario, rules):
    """LaTeX table of the responses and their alphas for one scenario."""
    bound = 2.0 - min(params["weights"])
    lines = [
        "\\begin{table}[h]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{lcc p{7.5cm}}",
        "\\hline",
        "\\textbf{Rule} & \\textbf{Max $\\hat{\\alpha}_{\\ell_2}$ (Mean)} & "
        "\\textbf{Max $\\hat{\\alpha}_{W_2}$ (Mean)} & \\textbf{Generated Response} \\\\",
        "\\hline",
    ]
    for _, r_key, title in rules:
        st_r = state[r_key]
        clean_txt = st_r["text"].replace("%", "\\%").replace("$", "\\$").replace("_", "\\_").replace("&", "\\&")
        clean_title = title.replace("l2", "$\\ell_2$")
        lines.append(
            f"{clean_title} & {_alpha_stat(st_r['alpha_l2'])} & {_alpha_stat(st_r['alpha_w2'])} & {clean_txt} \\\\"
        )
    lines += [
        "\\hline",
        "\\end{tabular}",
        (
            f"\\caption{{{scenario['title']}: persona-conditioned decoding, the arithmetic mean of the persona "
            f"distributions, and Maximum Nash Welfare with the $\\ell_2$ embedding utility and with the Wasserstein "
            f"utility; theoretical $(2 - \\lambda_{{\\min}})$-robust core bound ${bound:.2f}$.}}"
        ),
        "\\end{table}",
    ]
    return "\n".join(lines)


def params_for_json(params):
    out = dict(params)
    out["weights"] = [float(w) for w in params["weights"]]
    return out


def save_scenario_file(path, scenario, params, state, status, started_at, rules):
    """Atomically write one scenario's results (write to a temporary file, then rename)."""
    payload = {
        "status": status,  # "in_progress" or "complete"
        "scenario": scenario,
        "params": params_for_json(params),
        "started_at": started_at,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "trajectories": state,
        "latex_table": build_latex_table(state, params, scenario, rules),
    }
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def load_resumable_state(path, params):
    """Return (status, state, started_at) from an existing result file, ("params_mismatch", None, None)
    if it was produced with different settings, or None if it cannot be read."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if payload.get("params") != params_for_json(params):
        return "params_mismatch", None, None
    return payload.get("status"), payload.get("trajectories"), payload.get("started_at")


# =============================================================================
# 5. GENERATION LOOP
# =============================================================================
def run_trajectory(engine, scenario, rule_key, state, params, rng, max_new_tokens, progress, token_task,
                   on_step, log_steps):
    """Generate one response until an end-of-turn token (or the max_new_tokens cap) is reached."""
    st_r = state[rule_key]
    if st_r["finished"]:
        return

    while st_r["tokens"] < max_new_tokens:
        t0 = time.time()
        res = engine.step_single_rule(
            rule_key=rule_key,
            prefix=st_r["text"],
            system_prompts=scenario["system_prompts"],
            user_prompt=scenario["user_prompt"],
            weights=params["weights"],
            temp=params["temp"],
            top_k=params["top_k"],
            bridge_k=params["bridge_k"],
            min_syntax_prob=params["min_syntax_prob"],
            sample=params["sample"],
            top_p=params["top_p"],
            rng=rng,
            w2_c_mode=params["w2_c_mode"],
            w2_c_scale=params["w2_c_scale"],
            alpha_w2=params["alpha_w2"],
        )
        dt = time.time() - t0

        st_r["tokens"] += 1
        st_r["elapsed_s"] += dt
        st_r["last_token"] = res["next_piece"]
        st_r["alpha_l2"].append(res["alpha_l2"])
        st_r["alpha_w2"].append(res["alpha_w2"])
        if not res["solver_ok"]:
            st_r["solver_failures"] += 1
        st_r["last_top5"] = res["top5"]
        st_r["steps"].append(
            {
                "step": st_r["tokens"],
                "token_id": res["next_token_id"],
                "piece": res["next_piece"],
                "alpha_l2": res["alpha_l2"],
                "alpha_w2": res["alpha_w2"],
                "w2_C": res["w2_C"],
                "n_candidates": res["n_candidates"],
                "solver_ok": res["solver_ok"],
                "time_s": round(dt, 3),
                "top5": res["top5"],
            }
        )

        # The end-of-turn token (e.g. <|im_end|>) ends the response and is not added to the text. Any
        # other special token would corrupt the chat prompt, so it also ends the response.
        if res["is_end_of_turn"]:
            st_r["finished"], st_r["stop_reason"] = True, "end_of_turn"
        elif res["is_special"]:
            st_r["finished"], st_r["stop_reason"] = True, "special_token"
        else:
            st_r["token_ids"].append(res["next_token_id"])
            # Decode the full sequence (not piece by piece) so multi-byte characters render correctly.
            st_r["text"] = engine.tokenizer.decode(st_r["token_ids"])

        a_w2_str = "-" if res["alpha_w2"] is None else f"{res['alpha_w2']:.3f}"
        progress.update(
            token_task,
            advance=1,
            info=f"αl2={res['alpha_l2']:.3f} αW2={a_w2_str}  last={repr(res['next_piece'])[:20]}",
        )
        if log_steps:
            warn = "" if res["solver_ok"] else " [red](solver failed: used weighted mean)[/red]"
            progress.console.print(
                f"  [cyan]{short_rule_name(rule_key)}[/cyan] step {st_r['tokens']} ({dt:.2f}s): "
                f"chose [bold green]{repr(res['next_piece'])}[/bold green] "
                f"| Robust Block α: l2 = {res['alpha_l2']:.3f}, W2 = {a_w2_str}{warn}"
            )
        on_step()

        if st_r["finished"]:
            return

    st_r["finished"], st_r["stop_reason"] = True, "max_new_tokens"


def run_scenario(engine, scenario, s_idx, n_scen, params, rules, args, progress, tasks):
    """Generate (or resume) all responses for one scenario. Returns a row for the run summary."""
    scen_task, traj_task, token_task = tasks
    n_rules = len(rules)
    out_path = os.path.join(args.output_dir, f"{SCENARIO_NUMBER[scenario['key']]:02d}_{scenario['key']}.json")
    progress.update(scen_task, info=scenario["key"])
    progress.console.rule(f"[bold cyan]Scenario {s_idx}/{n_scen}: {scenario['title']}")

    state, started_at = init_state(rules), time.strftime("%Y-%m-%d %H:%M:%S")
    if os.path.exists(out_path) and not args.overwrite:
        loaded = load_resumable_state(out_path, params)
        if loaded is None:
            progress.console.print(f"[yellow]Could not read {out_path}; starting fresh.[/yellow]")
        elif loaded[0] == "params_mismatch":
            progress.console.print(
                f"[red]{out_path} was produced with different parameters; skipping. "
                f"Use --overwrite or another --output-dir.[/red]"
            )
            progress.advance(scen_task)
            progress.advance(traj_task, n_rules)
            return scenario, out_path, None, "skipped (params differ)"
        elif loaded[0] == "complete":
            progress.console.print(f"[green]{out_path} already complete; skipping (use --overwrite).[/green]")
            progress.advance(scen_task)
            progress.advance(traj_task, n_rules)
            return scenario, out_path, loaded[1], "already complete"
        else:
            state, started_at = loaded[1], loaded[2] or started_at
            progress.console.print(f"[yellow]Resuming unfinished trajectories from {out_path}.[/yellow]")

    # One random generator per scenario, so each result file is reproducible on its own.
    rng = np.random.default_rng(args.seed + s_idx)

    for _, r_key, _ in rules:
        st_r = state[r_key]
        progress.reset(
            token_task,
            total=args.max_new_tokens,
            completed=st_r["tokens"],
            description=f"  {scenario['key']} · {short_rule_name(r_key)}",
            info="",
        )
        run_trajectory(
            engine, scenario, r_key, state, params, rng, args.max_new_tokens, progress, token_task,
            on_step=lambda: save_scenario_file(out_path, scenario, params, state, "in_progress", started_at, rules),
            log_steps=not args.quiet,
        )
        # Show the bar as full once the response has ended.
        progress.update(token_task, total=max(st_r["tokens"], 1), completed=max(st_r["tokens"], 1))
        fail_note = f", solver fallbacks={st_r['solver_failures']}" if st_r["solver_failures"] else ""
        progress.console.print(
            f"[bold green]  ✔ {short_rule_name(r_key)} finished:[/bold green] {st_r['tokens']} tokens, "
            f"stop={st_r['stop_reason']}, {st_r['elapsed_s']:.1f}s{fail_note}"
        )
        save_scenario_file(out_path, scenario, params, state, "in_progress", started_at, rules)
        progress.advance(traj_task)

    save_scenario_file(out_path, scenario, params, state, "complete", started_at, rules)
    render_dashboard(state, params, scenario, rules)
    progress.console.print(f"[bold green][+] Saved {out_path}[/bold green]\n")
    progress.advance(scen_task)
    return scenario, out_path, state, "complete"


def print_run_summary(summary, rules):
    """Table of token counts and maximum alphas, per scenario and rule."""
    table = Table(title="Run summary", show_header=True, header_style="bold magenta", show_lines=True)
    table.add_column("#", justify="right")
    table.add_column("Scenario")
    table.add_column("Status")
    for _, r_key, _ in rules:
        table.add_column(f"{short_rule_name(r_key)}\ntokens / max αl2 / max αW2", justify="right")
    table.add_column("Output file")
    for s_idx, (scenario, out_path, state, status) in enumerate(summary, start=1):
        cells = []
        for _, r_key, _ in rules:
            if state and state[r_key]["alpha_l2"]:
                a_w2 = [v for v in state[r_key]["alpha_w2"] if v is not None]
                a_w2_str = f"{max(a_w2):.3f}" if a_w2 else "-"
                cells.append(f"{state[r_key]['tokens']} / {max(state[r_key]['alpha_l2']):.3f} / {a_w2_str}")
            else:
                cells.append("-")
        table.add_row(str(s_idx), scenario["key"], status, *cells, out_path)
    console.print(table)


# =============================================================================
# 6. COMMAND LINE
# =============================================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Fair LLM Choice Aggregation with three personas: pure personas, arithmetic mean, "
        "MNW (l2 embedding utility), and MNW (Wasserstein utility)"
    )
    model = parser.add_argument_group("model")
    model.add_argument(
        "--gguf-repo",
        type=str,
        default=DEFAULT_GGUF_REPO,
        help=f"Hugging Face repo with GGUF files (default: {DEFAULT_GGUF_REPO})",
    )
    model.add_argument(
        "--gguf-quant",
        type=str,
        default=DEFAULT_GGUF_QUANT,
        help="Quantization to download from --gguf-repo, spelled as in its file names "
        f"(default: {DEFAULT_GGUF_QUANT})",
    )
    model.add_argument(
        "--gguf-path",
        type=str,
        default=None,
        help="Local .gguf file (first shard if split). Skips the download; overrides --gguf-repo/--gguf-quant.",
    )
    model.add_argument(
        "--tokenizer",
        type=str,
        default=DEFAULT_TOKENIZER,
        help=f"Hugging Face tokenizer matching the GGUF model (default: {DEFAULT_TOKENIZER})",
    )
    model.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "auto"],
        help="'cpu' keeps every layer in CPU RAM; 'auto' offloads all layers to GPU if llama.cpp was built "
        "with GPU support.",
    )
    model.add_argument(
        "--threads", type=int, default=0, help="Number of CPU threads (0 = the CPUs allocated to this job)"
    )
    model.add_argument("--n-ctx", type=int, default=4096, help="llama.cpp context length (prompt + response)")
    model.add_argument(
        "--no-state-cache",
        action="store_true",
        help="Re-evaluate each persona prompt from scratch every step (slower; for debugging)",
    )

    run = parser.add_argument_group("scenarios and output")
    run.add_argument(
        "--scenarios",
        nargs="+",
        default=DEFAULT_SCENARIO_KEYS,
        choices=sorted(ALL_SCENARIOS.keys()) + ["all"],
        help="Scenario keys to run (default: all five three-persona scenarios)",
    )
    run.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Safety cap per response if no end-of-turn token is produced (default: 256)",
    )
    run.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help=f"Directory for per-scenario files (default: {OUTPUT_DIR_PREFIX}_<model name>)",
    )
    run.add_argument("--overwrite", action="store_true", help="Recompute scenarios even if a result file exists")
    run.add_argument("--quiet", action="store_true", help="Hide per-token log lines (progress bars remain)")

    agg = parser.add_argument_group("aggregation and decoding")
    agg.add_argument(
        "--weights",
        type=float,
        nargs="+",
        default=None,
        help="Entitlements of the personas, one per persona (normalized to sum to 1; default: equal)",
    )
    agg.add_argument(
        "--w2-c-mode",
        choices=["tight", "diameter"],
        default="tight",
        help="Constant C in the Wasserstein utility C - W2^2(x, p_i): 'tight' = smallest C keeping all "
        "utilities nonnegative on the candidate simplex (default); 'diameter' = largest squared embedding "
        "distance",
    )
    agg.add_argument(
        "--w2-c-scale",
        type=float,
        default=1.0,
        help="Multiply C by this factor (>= 1). Larger C moves MNW-W2 towards the Wasserstein barycenter.",
    )
    agg.add_argument(
        "--no-alpha-w2",
        action="store_true",
        help="Skip the Wasserstein robust-blocking diagnostic (saves time; it needs the POT package)",
    )
    agg.add_argument("--temp", type=float, default=1.2, help="Softmax temperature of the persona distributions")
    agg.add_argument("--top-k", type=int, default=30, help="Candidate tokens taken from each persona")
    agg.add_argument("--bridge-k", type=int, default=20, help="Extra 'bridge' candidate tokens near the personas' mean")
    agg.add_argument("--sample", action="store_true", help="Top-p sampling instead of greedy argmax")
    agg.add_argument("--top-p", type=float, default=0.85, help="Nucleus size for --sample")
    agg.add_argument("--seed", type=int, default=42, help="Random seed for --sample")
    return parser, parser.parse_args()


def main():
    parser, args = parse_args()

    if "all" in args.scenarios:
        scenario_keys = list(ALL_SCENARIOS.keys())
    else:
        scenario_keys = list(dict.fromkeys(args.scenarios))  # de-duplicate, keep order
    scenarios = [ALL_SCENARIOS[k] for k in scenario_keys]

    agent_counts = {len(s["system_prompts"]) for s in scenarios}
    if len(agent_counts) != 1:
        parser.error("All selected scenarios must have the same number of personas.")
    n_agents = agent_counts.pop()

    if args.weights is None:
        weights = np.full(n_agents, 1.0 / n_agents)
    else:
        if len(args.weights) != n_agents or min(args.weights) <= 0:
            parser.error(f"--weights needs {n_agents} positive numbers (one per persona).")
        weights = np.array(args.weights, dtype=np.float64)
        weights = weights / weights.sum()

    use_alpha_w2 = not args.no_alpha_w2
    if use_alpha_w2 and ot is None:
        console.print(
            "[yellow][!] POT is not installed (pip install pot); the Wasserstein robust-blocking diagnostic is "
            "skipped. The MNW-W2 rule itself does not need POT.[/yellow]"
        )
        use_alpha_w2 = False

    rules = build_rules(n_agents)
    model_label = model_label_from_args(args.gguf_path, args.gguf_repo, args.gguf_quant)
    if args.output_dir is None:
        safe_label = re.sub(r"[^A-Za-z0-9._-]+", "_", model_label)
        args.output_dir = f"{OUTPUT_DIR_PREFIX}_{safe_label}"

    # These settings are stored in every result file; a file is resumed only if they match exactly.
    params = {
        "model": model_label,
        "tokenizer": args.tokenizer,
        "rules": [r_key for _, r_key, _ in rules],
        "weights": weights,
        "w2_c_mode": args.w2_c_mode,
        "w2_c_scale": max(args.w2_c_scale, 1.0),
        "alpha_w2": use_alpha_w2,
        "temp": args.temp,
        "top_k": args.top_k,
        "bridge_k": args.bridge_k,
        "min_syntax_prob": MIN_SYNTAX_PROB,
        "sample": args.sample,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
    }
    os.makedirs(args.output_dir, exist_ok=True)

    gguf_path = resolve_gguf_path(args.gguf_path, args.gguf_repo, args.gguf_quant)
    engine = FairLLMChoiceAggregator(
        gguf_path=gguf_path,
        model_label=model_label,
        tokenizer_name=args.tokenizer,
        device_mode=args.device,
        num_threads=args.threads,
        n_ctx=args.n_ctx,
        use_state_cache=not args.no_state_cache,
    )

    n_scen = len(scenarios)
    n_rules = len(rules)
    console.print(
        f"[bold yellow][*] Running {n_scen} scenario(s) × {n_rules} trajectories ({n_agents} personas), each until "
        f"an end-of-turn token (cap {args.max_new_tokens} tokens). Output: {os.path.abspath(args.output_dir)}"
        f"[/bold yellow]\n"
    )

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TextColumn("{task.fields[info]}"),
        console=console,
    )

    summary = []
    with progress:
        tasks = (
            progress.add_task("[bold]Scenarios[/bold]", total=n_scen, info=""),
            progress.add_task("[bold]Trajectories[/bold]", total=n_scen * n_rules, info=""),
            progress.add_task("Tokens", total=args.max_new_tokens, info=""),
        )
        for s_idx, scenario in enumerate(scenarios, start=1):
            summary.append(run_scenario(engine, scenario, s_idx, n_scen, params, rules, args, progress, tasks))

    print_run_summary(summary, rules)


if __name__ == "__main__":
    main()
