"""Download the pretrained GoEmotions artifacts into the local models folder."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from src.config import LOCAL_MODELS_DIR

GITHUB_REPO = "Muhammad-Ali006/GoEmotions"
RELEASE_TAG = "v1.0.0-models"
ASSET_NAME = "goemotions-models-v1.zip"

REQUIRED_FILES = (
    "manifest.json",
    "tfidf_logreg.joblib",
    "bert_onnx/model.onnx",
    "bert_onnx/tokenizer.json",
)


def github_asset_url() -> str:
    """Return the release asset URL for the packaged artifacts."""
    return (
        f"https://github.com/{GITHUB_REPO}/releases/download/"
        f"{RELEASE_TAG}/{ASSET_NAME}"
    )


def download_github(destination: Path) -> Path:
    """Download the release archive and return its local path."""
    url = github_asset_url()
    print(f"Downloading {url}")
    request = urllib.request.Request(
        url, headers={"User-Agent": "goemotions-models-downloader"}
    )
    with urllib.request.urlopen(request) as response, open(destination, "wb") as handle:
        total = int(response.headers.get("Content-Length") or 0)
        downloaded = 0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
            downloaded += len(chunk)
            if total:
                print(
                    f"\r{downloaded / (1024 * 1024):.1f}"
                    f" / {total / (1024 * 1024):.1f} MB",
                    end="",
                )
    print()
    return destination


def download_kaggle(slug: str) -> Path:
    """Download a Kaggle dataset with kagglehub and return its cache path."""
    try:
        import kagglehub
    except ImportError as error:
        raise SystemExit(
            "kagglehub is required for Kaggle downloads: pip install kagglehub"
        ) from error
    cache_dir = Path(kagglehub.dataset_download(slug))
    print(f"Kaggle cache: {cache_dir}")
    return cache_dir


def extract_zip(archive_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(destination)


def copy_tree(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for item in source.rglob("*"):
        if item.is_file():
            target = destination / item.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(destination: Path, full: bool = True) -> None:
    """Check required files exist and optionally verify manifest hashes."""
    for relative in REQUIRED_FILES:
        path = destination / relative
        if not path.is_file():
            raise SystemExit(f"Missing required artifact: {path}")

    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files", {})

    if full:
        mismatched = []
        for relative, entry in files.items():
            path = destination / relative
            if not path.is_file() or sha256_file(path) != entry.get("sha256"):
                mismatched.append(relative)
        if mismatched:
            raise SystemExit(
                "Checksum verification failed for: " + ", ".join(sorted(mismatched))
            )

    print(f"Verified {len(files)} files against manifest.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from",
        dest="source",
        choices=("github", "kaggle"),
        default="github",
        help="Where to download the artifacts from (default: github).",
    )
    parser.add_argument(
        "--kaggle-dataset",
        default=None,
        help="Kaggle dataset slug such as owner/dataset-name (required for kaggle).",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=LOCAL_MODELS_DIR,
        help=f"Destination folder (default: {LOCAL_MODELS_DIR}).",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Only check required files, without hashing every artifact.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    destination = args.dest.expanduser().resolve()

    with tempfile.TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        if args.source == "github":
            archive = download_github(temp / ASSET_NAME)
            extract_zip(archive, destination)
        else:
            if not args.kaggle_dataset:
                raise SystemExit("--kaggle-dataset is required with --from kaggle")
            copy_tree(download_kaggle(args.kaggle_dataset), destination)

    verify(destination, full=not args.skip_verify)
    print(f"Artifacts ready in {destination}")


if __name__ == "__main__":
    main()
