"""Shared configuration, hardware profiling, Qwen3.5 formatting, and deduplication utilities.

Kept free of top-level ML imports (`torch`, `unsloth`, `transformers`) so CPU scripts
(`verifier.py`, `gen_synthetic.py`, `collect_python.py`, `build_dataset.py`,
`eval_gate.py --backend openai|mock`) work in a plain SpaceLang checkout.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Iterable, Iterator, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = Path(__file__).resolve().parent
GOLDEN_EVAL_PATH = TRAINING_DIR / "eval_golden.jsonl"

DEFAULT_BASE_MODEL = "unsloth/Qwen3.5-4B"
DEFAULT_HF_OWNER = "dawenwenL"
DEFAULT_HF_GGUF_REPO = f"{DEFAULT_HF_OWNER}/spacelang-qwen3.5-4b-gguf"
DEFAULT_HF_DATASET_REPO = f"{DEFAULT_HF_OWNER}/spacelang-qwen3.5-4b-dataset"
DEFAULT_DRIVE_ROOT = Path("/content/drive/MyDrive/spacelang-training")
DEFAULT_OPT_SP_CTX_SIZE = 8192

# Standard language-backbone linear layers on Qwen3.5 (text only; vision/mmproj excluded).
QWEN35_BASE_LANGUAGE_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
# Text-side Gated DeltaNet projection leaf names if exposed as nn.Linear on language layers.
QWEN35_DELTANET_CANDIDATE_MODULES: tuple[str, ...] = (
    "in_proj_qkvz",
    "in_proj_ba",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",
)
_EXCLUDED_MODULE_FRAGMENTS: tuple[str, ...] = (
    "vision",
    "visual",
    "merger",
    "mmproj",
    "patch_embed",
    "embed_tokens",
    "lm_head",
)

THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)
_FENCE_BLOCK_RE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)\r?\n[ \t]*```", re.DOTALL)
_SPASM_ANNOTATION_RE = re.compile(r"\s*;[^\n]*$")
_WS_RE = re.compile(r"\s+")


def ensure_repo_on_path() -> None:
    """Ensure the repository root is importable when running `python training/<script>.py`."""
    root_str = str(REPO_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


@dataclass(frozen=True)
class GPUProfile:
    """Hardware-scaled training defaults (L4 24 GB primary, A100 40/80 GB auto-scaled)."""

    name: str
    gpu_name: str
    vram_gb: float
    bf16: bool
    load_in_4bit: bool
    lora_r: int
    lora_alpha: int
    sft_max_seq_length: int
    sft_batch_size: int
    sft_grad_accum: int
    rest_em_batch_size: int
    rest_em_k: int
    grpo_num_generations: int
    grpo_max_prompt_length: int
    grpo_max_completion_length: int
    grpo_batch_size: int
    grpo_grad_accum: int
    eval_batch_size: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_gpu_profile(force_profile: str | None = None) -> GPUProfile:
    """Auto-detect CUDA VRAM and return safe BF16 LoRA settings for L4 / A100 / CPU."""
    req = (force_profile or "auto").strip().lower()
    gpu_name = "cpu"
    vram_gb = 0.0
    bf16_ok = False

    if req == "auto":
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                gpu_name = str(props.name)
                vram_gb = round(props.total_memory / (1024**3), 2)
                bf16_ok = bool(torch.cuda.is_bf16_supported())
        except Exception:  # noqa: BLE001
            gpu_name = "cpu"
            vram_gb = 0.0
            bf16_ok = False

    if req == "a100-80" or (req == "auto" and vram_gb >= 70.0):
        return GPUProfile(
            name="a100-80gb",
            gpu_name=gpu_name if gpu_name != "cpu" else "A100-80GB",
            vram_gb=vram_gb or 80.0,
            bf16=True,
            load_in_4bit=False,
            lora_r=64,
            lora_alpha=128,
            sft_max_seq_length=DEFAULT_OPT_SP_CTX_SIZE,
            sft_batch_size=8,
            sft_grad_accum=2,
            rest_em_batch_size=16,
            rest_em_k=8,
            grpo_num_generations=8,
            grpo_max_prompt_length=2048,
            grpo_max_completion_length=2048,
            grpo_batch_size=4,
            grpo_grad_accum=4,
            eval_batch_size=16,
        )

    if req in ("a100", "a100-40") or (req == "auto" and vram_gb >= 34.0):
        return GPUProfile(
            name="a100-40gb",
            gpu_name=gpu_name if gpu_name != "cpu" else "A100-40GB",
            vram_gb=vram_gb or 40.0,
            bf16=True,
            load_in_4bit=False,
            lora_r=32,
            lora_alpha=64,
            sft_max_seq_length=DEFAULT_OPT_SP_CTX_SIZE,
            sft_batch_size=4,
            sft_grad_accum=4,
            rest_em_batch_size=12,
            rest_em_k=8,
            grpo_num_generations=8,
            grpo_max_prompt_length=2048,
            grpo_max_completion_length=1536,
            grpo_batch_size=2,
            grpo_grad_accum=8,
            eval_batch_size=8,
        )

    if req in ("l4", "l4-24") or (req == "auto" and vram_gb >= 16.0):
        return GPUProfile(
            name="l4-24gb",
            gpu_name=gpu_name if gpu_name != "cpu" else "L4-24GB",
            vram_gb=vram_gb or 24.0,
            bf16=bf16_ok if req == "auto" else True,
            load_in_4bit=False,
            lora_r=32,
            lora_alpha=64,
            sft_max_seq_length=4096,
            sft_batch_size=2,
            sft_grad_accum=8,
            rest_em_batch_size=8,
            rest_em_k=8,
            grpo_num_generations=4,
            grpo_max_prompt_length=1536,
            grpo_max_completion_length=1024,
            grpo_batch_size=1,
            grpo_grad_accum=8,
            eval_batch_size=4,
        )

    return GPUProfile(
        name="cpu-or-small",
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        bf16=bf16_ok,
        load_in_4bit=False,
        lora_r=16,
        lora_alpha=32,
        sft_max_seq_length=2048,
        sft_batch_size=1,
        sft_grad_accum=4,
        rest_em_batch_size=2,
        rest_em_k=4,
        grpo_num_generations=2,
        grpo_max_prompt_length=1024,
        grpo_max_completion_length=512,
        grpo_batch_size=1,
        grpo_grad_accum=4,
        eval_batch_size=1,
    )


def resolve_qwen35_language_target_modules(
    model: Any,
    *,
    include_deltanet: bool = True,
) -> list[str]:
    """Return language-backbone-only nn.Linear module leaf names for Qwen3.5 LoRA.

    Explicitly skips vision encoder / multimodal projector / embedding / lm_head layers
    so GGUF merge produces a clean text-model GGUF without vision-adapter conflicts.
    """
    try:
        import torch.nn as nn  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001
        return list(QWEN35_BASE_LANGUAGE_MODULES)

    allowed = set(QWEN35_BASE_LANGUAGE_MODULES)
    if include_deltanet:
        allowed.update(QWEN35_DELTANET_CANDIDATE_MODULES)

    found: set[str] = set()
    vision_leaf_collisions: set[str] = set()
    for full_name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        low = full_name.lower()
        leaf = full_name.rsplit(".", 1)[-1]
        is_excluded = any(frag in low for frag in _EXCLUDED_MODULE_FRAGMENTS)
        if is_excluded:
            if leaf in allowed:
                vision_leaf_collisions.add(leaf)
            continue
        if leaf in allowed:
            found.add(leaf)

    # If a leaf name appears in BOTH vision and language subtrees (e.g. generic `out_proj`),
    # exclude it from leaf-name matching so PEFT never attaches LoRA to vision layers!
    safe = sorted(found - vision_leaf_collisions)
    if not safe:
        return list(QWEN35_BASE_LANGUAGE_MODULES)
    return safe


def format_messages_qwen35(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    add_generation_prompt: bool = False,
    enable_thinking: bool = False,
) -> str:
    """Apply the Qwen3.5 chat template with explicit `enable_thinking=False` parity."""
    msg_list = [{"role": str(m["role"]), "content": str(m["content"])} for m in messages]
    try:
        return str(
            tokenizer.apply_chat_template(
                msg_list,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
            )
        )
    except TypeError:
        # Fallback for older tokenizers whose Jinja template does not accept enable_thinking kwarg.
        return str(
            tokenizer.apply_chat_template(
                msg_list,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
        )


def has_think_leak(text: str) -> bool:
    """Return True if a non-thinking completion leaked `<think>` / `</think>` tags."""
    return bool(THINK_TAG_RE.search(text or ""))


def extract_code_block(text: str, *, prefer_langs: tuple[str, ...] = ("python", "py", "")) -> str:
    """Extract a fenced code block if present, otherwise return stripped raw text."""
    raw = (text or "").strip()
    matches = list(_FENCE_BLOCK_RE.finditer(raw))
    if not matches:
        return raw
    for m in matches:
        lang = (m.group(1) or "").strip().lower()
        if lang in prefer_langs:
            return m.group(2).strip()
    return matches[0].group(2).strip()


# ------------------------------------------------------------------ Canonical Hashing & Dedup


class _ASTCanonicalizer(ast.NodeTransformer):
    """Alpha-rename identifiers & strip docstrings so renamed duplicates hash identically."""

    def __init__(self) -> None:
        self._var_map: dict[str, str] = {}
        self._fn_map: dict[str, str] = {}
        self._preserve = frozenset(
            {
                "print",
                "input",
                "len",
                "int",
                "float",
                "str",
                "bool",
                "abs",
                "range",
                "type",
                "getattr",
                "setattr",
                "callable",
                "repr",
                "isinstance",
                "set",
                "list",
                "dict",
                "tuple",
                "sum",
                "min",
                "max",
                "sorted",
                "reversed",
                "enumerate",
                "zip",
                "map",
                "filter",
                "any",
                "all",
                "chr",
                "ord",
                "round",
                "pow",
                "divmod",
                "math",
                "random",
                "re",
                "std",
                "IntArray",
                "FloatArray",
                "ByteBuffer",
                "True",
                "False",
                "None",
            }
        )

    def _var(self, name: str) -> str:
        if name in self._preserve or name.startswith("__"):
            return name
        if name not in self._var_map:
            self._var_map[name] = f"v{len(self._var_map)}"
        return self._var_map[name]

    def _fn(self, name: str) -> str:
        if name in self._preserve or name.startswith("__"):
            return name
        if name not in self._fn_map:
            self._fn_map[name] = f"f{len(self._fn_map)}"
        return self._fn_map[name]

    @staticmethod
    def _strip_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
            and len(body) > 1
        ):
            return body[1:]
        return body

    def visit_Module(self, node: ast.Module) -> ast.AST:
        node.body = self._strip_docstring(node.body)
        return self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = self._fn(node.name)
        node.body = self._strip_docstring(node.body)
        return self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg = self._var(node.arg)
        node.annotation = None
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in self._fn_map:
            node.id = self._fn_map[node.id]
        else:
            node.id = self._var(node.id)
        return node


def canonical_ast_hash(py_src: str) -> str:
    """Return a renaming-invariant SHA-256 hex digest of Python source AST."""
    try:
        tree = ast.parse(py_src)
        canon = _ASTCanonicalizer().visit(tree)
        ast.fix_missing_locations(canon)
        dumped = ast.dump(canon, include_attributes=False)
    except SyntaxError:
        dumped = _WS_RE.sub(" ", py_src.strip())
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()[:24]


def canonical_spasm_hash(spasm_src: str) -> str:
    """Return a comment/whitespace-normalized SHA-256 hex digest of `.spasm` assembly."""
    lines: list[str] = []
    for raw in spasm_src.splitlines():
        cleaned = _SPASM_ANNOTATION_RE.sub("", raw).strip()
        if cleaned:
            lines.append(_WS_RE.sub(" ", cleaned))
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:24]


def _token_shingles(text: str, n: int = 5) -> set[int]:
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]", text.lower())
    if not tokens:
        return set()
    if len(tokens) < n:
        return {hash(" ".join(tokens)) & 0xFFFFFFFF}
    shingles: set[int] = set()
    for i in range(len(tokens) - n + 1):
        gram = " ".join(tokens[i : i + n])
        # Deterministic 32-bit FNV-1a-like digest via blake2b (fast & reproducible across processes).
        digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=4).digest()
        shingles.add(int.from_bytes(digest, "little"))
    return shingles


class NearDedupIndex:
    """Fast 5-gram Jaccard near-duplicate index using banded MinHash signatures.

    Designed to scale cleanly to 100k+ samples in O(N) time and memory while catching
    renamed/reformatted near-duplicates against `eval_golden.jsonl` and within datasets.
    """

    def __init__(
        self,
        *,
        threshold: float = 0.65,
        ngram: int = 5,
        num_hashes: int = 64,
        bands: int = 16,
    ) -> None:
        assert num_hashes % bands == 0
        self.threshold = threshold
        self.ngram = ngram
        self.num_hashes = num_hashes
        self.bands = bands
        self.rows_per_band = num_hashes // bands
        # Deterministic odd multipliers + offsets for fast universal hashing.
        self._coeffs: list[tuple[int, int]] = [
            (((i * 2654435761 + 1) | 1) & 0xFFFFFFFF, (i * 2246822519 + 3266489917) & 0xFFFFFFFF)
            for i in range(num_hashes)
        ]
        self._buckets: list[dict[tuple[int, ...], list[int]]] = [defaultdict(list) for _ in range(bands)]
        self._shingles: list[set[int]] = []

    def _signature(self, shingles: set[int]) -> list[int]:
        if not shingles:
            return [0] * self.num_hashes
        sig: list[int] = []
        for a, b in self._coeffs:
            m = 0xFFFFFFFF
            for s in shingles:
                v = ((a * s + b) & 0xFFFFFFFF)
                if v < m:
                    m = v
            sig.append(m)
        return sig

    def _band_keys(self, sig: list[int]) -> list[tuple[int, ...]]:
        r = self.rows_per_band
        return [tuple(sig[i * r : (i + 1) * r]) for i in range(self.bands)]

    def is_duplicate(self, text: str) -> bool:
        shingles = _token_shingles(text, self.ngram)
        if not shingles:
            return False
        sig = self._signature(shingles)
        candidates: set[int] = set()
        for band_idx, key in enumerate(self._band_keys(sig)):
            hits = self._buckets[band_idx].get(key)
            if hits:
                candidates.update(hits)
        for doc_id in candidates:
            other = self._shingles[doc_id]
            inter = len(shingles & other)
            union = len(shingles | other)
            if union > 0 and (inter / union) >= self.threshold:
                return True
        return False

    def add(self, text: str) -> bool:
        """Insert `text` if not a near-duplicate. Returns True if inserted, False if duplicate."""
        shingles = _token_shingles(text, self.ngram)
        if not shingles:
            return False
        sig = self._signature(shingles)
        candidates: set[int] = set()
        keys = self._band_keys(sig)
        for band_idx, key in enumerate(keys):
            hits = self._buckets[band_idx].get(key)
            if hits:
                candidates.update(hits)
        for doc_id in candidates:
            other = self._shingles[doc_id]
            inter = len(shingles & other)
            union = len(shingles | other)
            if union > 0 and (inter / union) >= self.threshold:
                return False
        doc_id = len(self._shingles)
        self._shingles.append(shingles)
        for band_idx, key in enumerate(keys):
            self._buckets[band_idx][key].append(doc_id)
        return True

    def __len__(self) -> int:
        return len(self._shingles)


# ------------------------------------------------------------------ Atomic JSON / JSONL I/O


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Stream JSON objects line-by-line from a UTF-8 JSONL file."""
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, 1):
            text = raw.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSONL: {exc}") from exc
            if isinstance(obj, dict):
                yield obj


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def write_jsonl_atomic(path: Path, records: Iterable[Mapping[str, Any]]) -> int:
    """Write JSONL atomically via a temporary sibling file and `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    count = 0
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                count += 1
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return count


def append_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> int:
    """Append JSONL records and flush immediately for Colab disconnect resilience."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
        fh.flush()
    return count


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    try:
        tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
