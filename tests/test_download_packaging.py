"""Public download index is versioned, immutable, and points to trusted DNS."""
import hashlib
import importlib.util
from html import unescape
from pathlib import Path

import pytest


@pytest.fixture
def publisher(tmp_path):
    root = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location("build_client_downloads", root / "scripts/build-client-downloads.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dist = tmp_path / "dist"
    dist.mkdir()
    names = ["ego_anno_client-0.9.3-py3-none-any.whl", "ego_anno_client-0.9.3.tar.gz"]
    for name in names:
        (dist / name).write_bytes(("public fixture: " + name).encode())
    return module.ClientDownloads(tmp_path / "public"), dist, names


def test_publication_index_and_checksums_use_one_explicit_093_release(publisher):
    publish, distributions, names = publisher
    publish.publish(distributions)
    target = publish.output / "v0.9.3"
    index = (target / "index.html").read_text()
    assert "https://anneal.dex-gem.com/client/v0.9.3/ego_anno_client-0.9.3-py3-none-any.whl" in index
    assert "https://anneal.dex-gem.com/client/v0.9.3/ego_anno_client-0.9.3.tar.gz" in index
    # Escape the hyphen so the removed repository name stays absent from source searches.
    assert "anneal\x2dsdk" not in index
    commands = unescape(index)
    base = "https://anneal.dex-gem.com/client/v0.9.3/"
    assert f'pip install "{base}{names[0]}"' in commands
    assert f'pip install "ego-anno-client[render] @ {base}{names[0]}"' in commands
    assert f'pip install "{base}{names[1]}"' in commands
    assert '<a href="SHA256SUMS">SHA256SUMS</a>' in index
    assert "dex-gem.ai" not in index and "0.6.5" not in index
    sums = (target / "SHA256SUMS").read_text()
    for name in names:
        assert hashlib.sha256((target / name).read_bytes()).hexdigest() + "  " + name in sums
    assert sorted(p.name for p in target.iterdir()) == sorted(names + ["index.html", "SHA256SUMS"])
    publish.publish(distributions)  # exact public artifact replay is allowed


def test_published_artifacts_cannot_be_mutated(publisher):
    publish, distributions, names = publisher
    publish.publish(distributions)
    (distributions / names[0]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="refusing to change a published client artifact"):
        publish.publish(distributions)


def test_missing_distribution_is_an_explicit_error(publisher):
    publish, distributions, names = publisher
    (distributions / names[-1]).unlink()
    with pytest.raises(FileNotFoundError):
        publish.publish(distributions)
    assert not publish.output.exists()
