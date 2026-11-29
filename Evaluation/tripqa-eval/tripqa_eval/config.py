"""Run configuration.

One YAML file describes a whole run: which TSVs to read, which model answers,
which model judges, and how scores are aggregated. Any value can be overridden
from the command line with --set section.key=value, so the same file works for
the pilot and the full run.
"""

from __future__ import annotations

import copy
import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

CATEGORIES = (
    "global_reasoning",
    "plan_verification",
    "dependency_impact",
    "constraint_compliance",
    "environmental_evidence",
    "counterfactual_intervention",
    "hidden_assumption",
)

# Bump when a prompt changes, so outputs made with different prompts never mix
# in one run directory (the run meta guard compares these).
ANSWER_PROMPT_VERSION = "answer-v3"
JUDGE_PROMPT_VERSION = "judge-v2"
INTENT_PROMPT_VERSION = "intent-v1"


@dataclass
class DatasetSpec:
    name: str          # used inside item ids, e.g. "3day:12:plan_verification:4"
    path: str


@dataclass
class ModelConfig:
    backend: str = "vllm"                 # vllm | openai | mock
    model: str = "Qwen/Qwen3.5-9B"
    enable_thinking: Optional[bool] = False  # passed to the chat template; None = do not pass
    max_model_len: int = 32768
    max_tokens: int = 4096
    min_tokens_left: int = 256            # skip a prompt if fewer generation tokens remain
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0                        # 0 = disabled
    seed: int = 42
    sampling_kwargs: dict = field(default_factory=dict)  # extra vllm SamplingParams / OpenAI body fields
    # vLLM offline engine
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.90
    dtype: str = "auto"
    trust_remote_code: bool = True
    llm_kwargs: dict = field(default_factory=dict)       # passed to vllm.LLM(...) unchanged
    chunk_size: int = 1000                # prompts per engine call; results are saved after each
    # OpenAI-compatible server (e.g. `vllm serve`)
    base_url: str = "http://localhost:8000/v1"
    api_key: str = "EMPTY"
    concurrency: int = 32
    request_timeout: float = 900.0
    max_retries: int = 3
    tokenizer: Optional[str] = None       # HF tokenizer for exact token counts (openai backend)
    # mock backend (local testing only): echo_gt | perturb | blank
    mock_mode: str = "echo_gt"
    # judge only
    structured_output: bool = True
    include_context: bool = False
    max_reasoning_chars: int = 6000       # model reasoning longer than this is cut (head + tail) for the judge

    def behaviour(self) -> dict:
        """Fields that change model outputs. A run directory refuses to mix them."""
        keys = ("backend", "model", "enable_thinking", "max_tokens", "temperature",
                "top_p", "top_k", "seed", "sampling_kwargs", "mock_mode")
        return {k: getattr(self, k) for k in keys}


@dataclass
class ScoringConfig:
    bootstrap_samples: int = 1000
    ci: float = 0.95
    seed: int = 7
    # How the answer verdict is decided when both sources exist:
    #   fact_first  - a deterministic match counts as correct whatever the judge says
    #   judge_first - the judge decides; the fact check only audits it
    # `agreement` reports which rule agrees better with the human labels.
    answer_rule: str = "fact_first"


@dataclass
class Config:
    run_name: str = "baseline"
    output_dir: str = "outputs"
    datasets: list = field(default_factory=list)
    categories: tuple = CATEGORIES
    gt_overrides: Optional[str] = None
    candidate: ModelConfig = field(default_factory=ModelConfig)
    judge: ModelConfig = field(default_factory=lambda: ModelConfig(
        model="google/gemma-3-27b-it", enable_thinking=None, max_tokens=700,
        max_model_len=16384, chunk_size=2000))
    intent: ModelConfig = field(default_factory=lambda: ModelConfig(max_tokens=64, max_model_len=4096))
    scoring: ScoringConfig = field(default_factory=ScoringConfig)

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.run_name


def _set_dotted(tree: dict, dotted: str, raw_value: str) -> None:
    """Apply one --set override. Values are parsed as YAML, so 'false', '0.2' and '[a,b]' work."""
    keys = dotted.split(".")
    node = tree
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = yaml.safe_load(raw_value)


def _build_model(section: Optional[dict], default: ModelConfig) -> ModelConfig:
    merged = dataclasses.asdict(default)
    for k, v in (section or {}).items():
        if k not in merged:
            raise ValueError(f"unknown model setting '{k}'")
        merged[k] = v
    return ModelConfig(**merged)


def load_config(path: Optional[str], overrides: Optional[list] = None,
                run_name: Optional[str] = None) -> Config:
    raw: dict = {}
    if path:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    raw = copy.deepcopy(raw)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got '{item}'")
        key, value = item.split("=", 1)
        _set_dotted(raw, key.strip(), value)

    base = Config()
    unknown = set(raw) - {f.name for f in dataclasses.fields(Config)}
    if unknown:
        raise ValueError(f"unknown config section(s): {sorted(unknown)}")

    datasets = [DatasetSpec(**d) for d in raw.get("datasets", [])]
    names = [d.name for d in datasets]
    if len(set(names)) != len(names):
        raise ValueError(f"dataset names must be unique, got {names}")
    categories = tuple(raw.get("categories") or CATEGORIES)
    bad = set(categories) - set(CATEGORIES)
    if bad:
        raise ValueError(f"unknown categories: {sorted(bad)}")

    cfg = Config(
        run_name=run_name or raw.get("run_name", base.run_name),
        output_dir=raw.get("output_dir", base.output_dir),
        datasets=datasets,
        categories=categories,
        gt_overrides=raw.get("gt_overrides"),
        candidate=_build_model(raw.get("candidate"), base.candidate),
        judge=_build_model(raw.get("judge"), base.judge),
        intent=_build_model(raw.get("intent"), _intent_default(raw.get("candidate"), base)),
        scoring=ScoringConfig(**{**dataclasses.asdict(base.scoring), **(raw.get("scoring") or {})}),
    )
    return cfg


def _intent_default(candidate_raw: Optional[dict], base: Config) -> ModelConfig:
    """The intent probe tests the same model as the answer stage unless told otherwise."""
    cand = _build_model(candidate_raw, base.candidate)
    # a one-line label needs no thinking; a model that always thinks needs intent.max_tokens raised
    thinking = None if cand.enable_thinking is None else False
    return dataclasses.replace(cand, max_tokens=64, max_model_len=4096, min_tokens_left=16,
                               enable_thinking=thinking, temperature=0.0)


def dump_config(cfg: Config, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dataclasses.asdict(cfg)
    data["categories"] = list(cfg.categories)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(json.loads(json.dumps(data)), f, sort_keys=False)
