import sys
from pathlib import Path

import pytest

from finrank.runs import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import eval_test  # noqa: E402


def test_finished_systems_are_not_evaluated_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "reports").mkdir()
    for name in eval_test.SYSTEMS:
        (tmp_path / "reports" / f"test_{name}.json").write_text("{}")
    monkeypatch.setattr(eval_test, "ROOT", tmp_path)
    monkeypatch.setattr(eval_test, "load_corpus", lambda: pytest.fail("must stop before loading"))
    with pytest.raises(SystemExit, match="already"):
        eval_test.main()
