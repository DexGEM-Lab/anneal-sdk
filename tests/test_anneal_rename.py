"""Tests for canonical `anneal` package rename and `ego_anno` compatibility shims."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import anneal
import anneal.chunking
import anneal.cli
import anneal.client
import anneal.e2e
import anneal.imu
import anneal.media
import anneal.meta_validation
import anneal.rendering
import anneal.rendering.labels
import anneal.transport
import ego_anno
import ego_anno.chunking
import ego_anno.cli
import ego_anno.client
import ego_anno.e2e
import ego_anno.imu
import ego_anno.media
import ego_anno.meta_validation
import ego_anno.rendering
import ego_anno.rendering.labels
import ego_anno.transport


def test_anneal_exports_and_client_aliases() -> None:
    assert anneal.AnnealClient is anneal.Client
    assert anneal.AnnealClient is anneal.EgoAnnoClient
    assert anneal.AnnealClient is ego_anno.EgoAnnoClient
    assert anneal.__version__ == ego_anno.__version__
    assert anneal.transport.SERVICE_URL == ego_anno.transport.SERVICE_URL


def test_ego_anno_submodules_share_canonical_identity() -> None:
    assert ego_anno.chunking is anneal.chunking
    assert ego_anno.cli is anneal.cli
    assert ego_anno.client is anneal.client
    assert ego_anno.e2e is anneal.e2e
    assert ego_anno.imu is anneal.imu
    assert ego_anno.media is anneal.media
    assert ego_anno.meta_validation is anneal.meta_validation
    assert ego_anno.rendering is anneal.rendering
    assert ego_anno.rendering.labels is anneal.rendering.labels
    assert ego_anno.transport is anneal.transport
    assert (Path(anneal.rendering.__file__).parent / "provenance.json").is_file()


def test_ego_anno_rendering_labels_supports_direct_file_spec_loading() -> None:
    labels_path = Path(__file__).resolve().parents[1] / "src" / "ego_anno" / "rendering" / "labels.py"
    spec = importlib.util.spec_from_file_location("ego_anno_rendering_labels_real", labels_path)
    assert spec is not None and spec.loader is not None
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    assert hasattr(loaded, "content_sha256")
    assert hasattr(loaded, "validate_sidecar")
    assert hasattr(loaded, "render_identity")
    assert loaded.RENDERER_VERSION == anneal.rendering.labels.RENDERER_VERSION


def test_python_module_cli_entrypoints() -> None:
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc_anneal = subprocess.run(
        [sys.executable, "-m", "anneal", "--version"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    proc_legacy = subprocess.run(
        [sys.executable, "-m", "ego_anno", "--version"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert anneal.__version__ in proc_anneal.stdout
    assert proc_anneal.stdout == proc_legacy.stdout
