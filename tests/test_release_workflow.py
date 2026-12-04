"""Release guard regressions using only the Python standard library."""
import os
from pathlib import Path
import re
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")


def run_scripts():
    """Extract literal and single-line run values from this workflow's steps."""
    lines = WORKFLOW.splitlines()
    scripts = []
    for index, line in enumerate(lines):
        match = re.fullmatch(r"( +)run: (.*)", line)
        if not match:
            continue
        indent, value = match.groups()
        if value != "|":
            scripts.append(value + "\n")
            continue
        body = []
        prefix = indent + "  "
        for following in lines[index + 1:]:
            if following.strip() and not following.startswith(prefix):
                break
            body.append(following[len(prefix):] if following.strip() else "")
        scripts.append("\n".join(body) + "\n")
    return scripts


class ReleaseWorkflowTests(unittest.TestCase):
    def test_serialized_with_timeout_and_public_runner(self):
        self.assertRegex(WORKFLOW, r"(?m)^concurrency:\n  group: sdk-release-\$\{\{ github.ref \}\}\n  cancel-in-progress: false$")
        self.assertRegex(WORKFLOW, r"(?m)^    timeout-minutes: [1-9][0-9]*$")
        self.assertIn("runs-on: ubuntu-latest", WORKFLOW)

    def test_main_ancestry(self):
        self.assertIn("fetch-depth: 0", WORKFLOW)
        scripts = "\n".join(run_scripts())
        fetch = "git fetch origin refs/heads/main:refs/remotes/origin/main"
        check = 'git merge-base --is-ancestor "$GITHUB_SHA" origin/main'
        self.assertIn(fetch, scripts)
        self.assertIn(check, scripts)
        self.assertLess(scripts.index(fetch), scripts.index(check))
        self.assertLess(scripts.index(check), scripts.index("python -m build"))

    def test_immutable_publish(self):
        self.assertNotIn("--clobber", WORKFLOW)
        self.assertNotIn("gh release upload", WORKFLOW)
        self.assertNotIn("gh release delete", WORKFLOW)
        self.assertEqual(WORKFLOW.count("gh release create "), 1)
        self.assertIn("--verify-tag", WORKFLOW)

    def test_checksums_generated_verified_and_published(self):
        scripts = "\n".join(run_scripts())
        generate = "sha256sum -- *.whl *.tar.gz > SHA256SUMS"
        verify = "sha256sum -c SHA256SUMS"
        self.assertIn(generate, scripts)
        self.assertIn(verify, scripts)
        self.assertLess(scripts.index(generate), scripts.index(verify))
        self.assertLess(scripts.index(verify), scripts.index("gh release create"))
        self.assertIn("dist/*.whl dist/*.tar.gz dist/SHA256SUMS", scripts)

    def test_strict_version_guard(self):
        script = next(script for script in run_scripts() if "import tomllib" in script)
        python = script.split("python - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
        import tomllib
        version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
        for tag, accepted in [
            (f"v{version}", True), (version, False), ("v01.2.3", False),
            ("v1.02.3", False), ("v1.2.03", False), (f"v{version}-rc.1", False),
            (f"v{version}+build", False), ("v999.999.999", False),
        ]:
            with self.subTest(tag=tag):
                result = subprocess.run(
                    ["python3", "-c", python], cwd=ROOT,
                    env={**os.environ, "TAG_NAME": tag}, capture_output=True, text=True,
                )
                self.assertEqual(result.returncode == 0, accepted, result.stderr)
        self.assertIn('Path("src/ego_anno/__init__.py")', python)
        self.assertIn("match.group(1) != tag_version", python)

    def test_every_bash_step_has_valid_syntax(self):
        scripts = run_scripts()
        self.assertTrue(scripts)
        self.assertEqual(len(scripts), len(re.findall(r"(?m)^ +run:", WORKFLOW)))
        for index, script in enumerate(scripts):
            with self.subTest(step=index):
                result = subprocess.run(["bash", "-n"], input=script, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
