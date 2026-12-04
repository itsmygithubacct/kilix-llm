"""Checkout layout. Machine-specific roots come from the environment."""

from __future__ import annotations

import os

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VENDOR_DIR = os.path.join(REPO_DIR, "third_party", "llama.cpp")
PIN_PATH = os.path.join(REPO_DIR, "third_party", "llama.cpp.pin")
PATCH_DIR = os.path.join(REPO_DIR, "patches")
SCRIPTS_DIR = os.path.join(REPO_DIR, "scripts")


def gpu_terminal_home() -> str:
    return os.environ.get(
        "GPU_TERMINAL_HOME", os.path.expanduser("~/.local/gpu_terminal")
    )


def build_dir(backend: str = "cpu") -> str:
    override = os.environ.get("KILIX_LLM_BUILD_DIR")
    if override:
        return override
    name = "llama.cpp" if backend == "cpu" else f"llama.cpp-{backend}"
    return os.path.join(REPO_DIR, "build", name)


def bin_dir(backend: str = "cpu") -> str:
    return os.path.join(build_dir(backend), "bin")


def models_dir() -> str:
    override = os.environ.get("KILIX_LLM_MODELS_DIR")
    if override:
        return override
    return os.path.join(gpu_terminal_home(), "kilix-llm", "models")


def kilix_data_home() -> str:
    """Kilix's data root, resolved as Kilix resolves it.

    KILIX_DATA_HOME, else $KILIX_STORAGE_HOME/data, else
    ${GPU_TERMINAL_HOME:-~/.local/gpu_terminal}/kilix/data.
    """
    base = os.environ.get("GPU_TERMINAL_HOME") or os.path.join(
        os.path.expanduser("~"), ".local", "gpu_terminal")
    storage = os.environ.get("KILIX_STORAGE_HOME") or os.path.join(base, "kilix")
    storage = os.path.abspath(os.path.expanduser(storage))
    value = os.environ.get("KILIX_DATA_HOME") or os.path.join(storage, "data")
    return os.path.abspath(os.path.expanduser(value))


def content_assets_dir() -> str:
    """Where `kilix models install ID` puts each model, in a directory named ID."""
    return os.path.join(kilix_data_home(), "desktop-apps", "assets")
