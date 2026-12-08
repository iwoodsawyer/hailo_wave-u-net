"""Upload verified assets to a draft release in an explicitly specified GitHub repo."""

import argparse
import re
import subprocess

from download_weights import ROOT
from stage_release import verify_assets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="OWNER/REPOSITORY")
    parser.add_argument("--tag", required=True, help="A tag already pushed to GitHub")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.repo):
        parser.error("--repo must be OWNER/REPOSITORY")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*", args.tag):
        parser.error("--tag must be a non-option Git tag")
    assets = verify_assets(ROOT / "release-assets")
    subprocess.run([
        "gh", "release", "create", args.tag, "--repo", args.repo, "--verify-tag",
        "--draft", "--title", f"Wave-U-Net Hailo-10H {args.tag}",
        "--notes-file", str(ROOT / "RELEASE_NOTES.md"), *map(str, assets),
    ], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
