# task_config.py
import json, os
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import config
from data.constants import CEM_TREATMENTS, MV_TREATMENTS, CARDIOVASCULAR_TREATMENTS
from data.iql_dataset import IQLTransitionDataset

ACTION_SPACE_REGISTRY = {"CEM_TREATMENTS": CEM_TREATMENTS, "MV_TREATMENTS": MV_TREATMENTS, "CARDIOVASCULAR_TREATMENTS": CARDIOVASCULAR_TREATMENTS}
REWARD_FN_REGISTRY = {
    "sofa_delta_reward": IQLTransitionDataset.sofa_delta_reward,
    "map_spo_reward": IQLTransitionDataset.map_spo_reward,
    "cv_reward": IQLTransitionDataset.cv_reward,
}
SYNTHETIC_REWARD_FN_REGISTRY = {
    "sofa_delta_reward": IQLTransitionDataset.sofa_delta_synthetic,
    "map_spo_reward": IQLTransitionDataset.map_spo_synthetic,
    "cv_reward": IQLTransitionDataset.cv_reward_synthetic,
}
REGISTRY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "task_registry.json")

CURRENT_TASK = "3h_mv_map_reward"   

#meddreamer-like task: "3h_mv_map_reward"
#cardiovascular-task: "3h_cardiovascular"

@dataclass
class Task:
    tag: str
    encoder_checkpoint: str
    train_cache: str
    val_cache: str
    sweep_results: str
    action_space_name: str
    reward_fn_name: str
    training_log: str = ""
    policies: Dict[str, List[str]] = field(default_factory=dict)
    finetune_sets: Dict[str, List[str]] = field(default_factory=dict)

    @property
    def action_space(self): return ACTION_SPACE_REGISTRY[self.action_space_name]
    @property
    def reward_fn(self): return REWARD_FN_REGISTRY[self.reward_fn_name]
    @property
    def synthetic_reward_fn(self): return SYNTHETIC_REWARD_FN_REGISTRY[self.reward_fn_name]
    @property
    def results_dir(self):
        d = os.path.join(config.RESULTS_DIR, self.tag)
        os.makedirs(d, exist_ok=True)
        return d


def _load_registry():
    if not os.path.exists(REGISTRY_PATH): return {}
    with open(REGISTRY_PATH) as f: return json.load(f)

def _save_registry(reg):
    with open(REGISTRY_PATH, 'w') as f: json.dump(reg, f, indent=2)

def get_task(tag=None) -> Task:
    if tag is None:
        tag = CURRENT_TASK
        print(f"[task_config] no task given — using config.CURRENT_TASK = '{tag}'")
    reg = _load_registry()
    if tag not in reg:
        raise KeyError(f"Unknown task '{tag}'. Available: {list(reg.keys())}")
    return Task(tag=tag, **reg[tag])

def update_task_field(tag, **fields):
    """Called by pipeline stages at the moment an artifact is produced — no manual pasting."""
    reg = _load_registry()
    reg.setdefault(tag, {}).update(fields)
    _save_registry(reg)
    print(f"[task_config] updated '{tag}': {fields}")

def register_task(tag, **fields):
    reg = _load_registry()
    reg[tag] = fields
    _save_registry(reg)