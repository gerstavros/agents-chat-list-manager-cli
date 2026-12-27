"""Guard against drift between the GUI tree (app/) and the CLI copy (core/).

The CLI repo carries a hand-maintained duplicate of the GUI's shared logic
(app/*.py, app/adapters/*.py) and of its test suite (tests/*.py with the
`core.` imports rewritten to `core.`). This test runs only when the sibling
checkout is present next to this repo (the normal layout under
agents-chat-manager/): it fails on any divergence in shared source files,
tests, or fixtures. Standalone clones of either repo skip it.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
IS_GUI = (REPO_ROOT / "app").is_dir()
OWN_PKG = "app" if IS_GUI else "core"
SIBLING_DIR = "agents-chat-list-manager-cli" if IS_GUI else "agents-chat-list-manager"
SIBLING_ROOT = REPO_ROOT.parent / SIBLING_DIR
SIBLING_PKG = "core" if IS_GUI else "app"

# Pieces that legitimately exist only in the GUI tree, and therefore are not
# part of the shared copy in the CLI's core/.
GUI_ONLY_DIRS = {"ui"}
GUI_ONLY_FILES = {"i18n.py", "logging_setup.py"}
IGNORED_DIRS = {"__pycache__"}

# The only allowed difference between the two test suites: the package name
# in imports (and in mock.patch targets).
_PKG_REF_RE = re.compile(r"\b(?:app|core)(?=\.)|((?:from|import) )(?:app|core)\b")


def _normalize_pkg_refs(text: str) -> str:
    return _PKG_REF_RE.sub(lambda m: f"{m.group(1)}PKG" if m.group(1) else "PKG", text)


def _source_files(tree_root: Path, pkg_name: str) -> set[str]:
    base = tree_root / pkg_name
    files: set[str] = set()
    for path in base.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(base)
        if any(part in IGNORED_DIRS for part in rel.parts):
            continue
        if rel.parts[0] in GUI_ONLY_DIRS:
            continue
        if len(rel.parts) == 1 and rel.name in GUI_ONLY_FILES:
            continue
        files.add(rel.as_posix())
    return files


def _test_files(tree_root: Path) -> set[str]:
    base = tree_root / "tests"
    files: set[str] = set()
    for path in base.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(base)
        if any(part in IGNORED_DIRS for part in rel.parts):
            continue
        files.add(rel.as_posix())
    return files


@unittest.skipUnless(
    SIBLING_ROOT.is_dir() and (SIBLING_ROOT / SIBLING_PKG).is_dir(),
    f"sibling checkout {SIBLING_DIR}/ not found next to this repo",
)
class TreeSyncTest(unittest.TestCase):
    maxDiff = None

    def test_shared_source_files_are_identical(self):
        own_files = _source_files(REPO_ROOT, OWN_PKG)
        sibling_files = _source_files(SIBLING_ROOT, SIBLING_PKG)
        self.assertEqual(
            own_files,
            sibling_files,
            f"shared file list drifted between {OWN_PKG}/ and sibling {SIBLING_PKG}/",
        )
        for rel in sorted(own_files):
            own = (REPO_ROOT / OWN_PKG / rel).read_bytes()
            sibling = (SIBLING_ROOT / SIBLING_PKG / rel).read_bytes()
            self.assertEqual(
                own,
                sibling,
                f"{OWN_PKG}/{rel} differs from {SIBLING_DIR}/{SIBLING_PKG}/{rel} "
                f"- run ./sync-shared.sh from the parent directory",
            )

    def test_test_suites_and_fixtures_match(self):
        own_files = _test_files(REPO_ROOT)
        sibling_files = _test_files(SIBLING_ROOT)
        self.assertEqual(
            own_files,
            sibling_files,
            "test file list drifted between the two repos",
        )
        for rel in sorted(own_files):
            own_path = REPO_ROOT / "tests" / rel
            sibling_path = SIBLING_ROOT / "tests" / rel
            if rel.endswith(".py"):
                own = _normalize_pkg_refs(own_path.read_text(encoding="utf-8"))
                sibling = _normalize_pkg_refs(sibling_path.read_text(encoding="utf-8"))
                self.assertEqual(
                    own,
                    sibling,
                    f"tests/{rel} differs beyond the {OWN_PKG}./{SIBLING_PKG}. import prefix "
                    f"- run ./sync-shared.sh from the parent directory",
                )
            else:
                self.assertEqual(
                    own_path.read_bytes(),
                    sibling_path.read_bytes(),
                    f"tests/{rel} differs between the two repos",
                )


if __name__ == "__main__":
    unittest.main()
