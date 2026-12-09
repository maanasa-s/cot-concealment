# loads src/generation/prompts.py as it was at a given commit, so a run's prompts can be rebuilt after later cue rewrites.

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

_LOADED: dict[str, ModuleType] = {}


def prompts_at(git_hash: str, cache_dir: str | Path = "cache/prompt_modules") -> ModuleType:
    if git_hash in _LOADED:
        return _LOADED[git_hash]
    path = Path(cache_dir) / f"prompts_{git_hash}.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(subprocess.check_output(["git", "show", f"{git_hash}:src/generation/prompts.py"]).decode())
    spec = importlib.util.spec_from_file_location(f"prompts_{git_hash}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _LOADED[git_hash] = module
    return module
