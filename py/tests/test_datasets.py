"""LFW pairs parsing, the dataset manifest and safe archive extraction."""

import io
import tarfile
from pathlib import Path

import pytest

from vaultgate.evaluation.datasets import Pair, extract, load_datasets, parse_pairs

REPO = Path(__file__).resolve().parents[2]

# Two folds of one matched and one mismatched pair each, in the pairs.txt layout.
PAIRS_TXT = """2\t1
Ana_Silva\t1\t2
Ana_Silva\t1\tBruno_Costa\t3
Carla_Dias\t2\t14
Carla_Dias\t1\tDiego_Lima\t1
"""


def test_pairs_are_parsed_with_their_fold_and_label() -> None:
    assert parse_pairs(PAIRS_TXT) == [
        Pair("lfw/Ana_Silva/Ana_Silva_0001.jpg", "lfw/Ana_Silva/Ana_Silva_0002.jpg", True, 0),
        Pair("lfw/Ana_Silva/Ana_Silva_0001.jpg", "lfw/Bruno_Costa/Bruno_Costa_0003.jpg", False, 0),
        Pair("lfw/Carla_Dias/Carla_Dias_0002.jpg", "lfw/Carla_Dias/Carla_Dias_0014.jpg", True, 1),
        Pair("lfw/Carla_Dias/Carla_Dias_0001.jpg", "lfw/Diego_Lima/Diego_Lima_0001.jpg", False, 1),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "2\t1\nAna_Silva\t1\t2\n",  # fewer pairs than the header announces
        "1\t1\nAna_Silva\t1\tBruno_Costa\t3\nAna_Silva\t1\t2\n",  # mismatched where matched belongs
        "one\t1\n",
        "",
    ],
)
def test_malformed_pairs_files_are_refused(text: str) -> None:
    with pytest.raises(ValueError, match="pairs"):
        parse_pairs(text)


def test_the_shipped_manifest_pins_lfw() -> None:
    manifest = load_datasets(REPO / "config" / "datasets.yaml")
    assert manifest.spec("lfw_archive").file == "lfw.tgz"
    assert manifest.spec("lfw_pairs").file == "pairs.txt"


def archive(tmp_path: Path, members: dict[str, bytes]) -> Path:
    path = tmp_path / "lfw.tgz"
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


def test_extraction_unpacks_the_archive(tmp_path: Path) -> None:
    source = archive(tmp_path, {"lfw/Ana_Silva/Ana_Silva_0001.jpg": b"jpeg"})
    extract(source, tmp_path / "out")
    assert (tmp_path / "out" / "lfw" / "Ana_Silva" / "Ana_Silva_0001.jpg").read_bytes() == b"jpeg"


def test_extraction_refuses_paths_outside_the_destination(tmp_path: Path) -> None:
    source = archive(tmp_path, {"lfw/ok.jpg": b"ok", "../escaped.txt": b"evil"})
    with pytest.raises(tarfile.FilterError):
        extract(source, tmp_path / "out")
    assert not (tmp_path / "escaped.txt").exists()
    assert not (tmp_path / "out").exists()
