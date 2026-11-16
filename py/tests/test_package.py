import re

import vaultgate


def test_version_is_semantic() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+", vaultgate.__version__)
