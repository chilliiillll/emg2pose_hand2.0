"""Build or recover deduplicated experiment sources from pinned Git trees."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "archive"


def git(*args):
    return subprocess.check_output(["git", *args])


def build():
    branches = {}
    objects = {}
    weights = []
    for line in sorted(git("ls-remote", "--heads", "origin").decode().splitlines()):
        commit, ref = line.split()
        name = ref.removeprefix("refs/heads/")
        files = {}
        branches[name] = dict(commit=commit, files=files)
        for row in git("ls-tree", "-rlz", commit).decode().split("\0"):
            if not row:
                continue
            meta, path = row.split("\t", 1)
            mode, kind, oid, size = meta.split()
            if kind != "blob" or mode == "120000":
                continue
            if path.endswith((".pt", ".ckpt", ".pth")):
                weights.append("\t".join([name, commit, path, oid, size]))
            if not (path.endswith((".py", ".sh", ".yaml", ".yml", ".toml", "config.json", "requirements.txt"))
                    or (path.endswith(".csv") and int(size) < 200000 and
                        re.search("summary|comparison|metrics|_gain", path, re.I))):
                continue
            if oid not in objects:
                data = git("cat-file", "blob", oid)
                if re.search(rb"gh[pousr]_|github_pat_|PRIVATE KEY|https://[^ /\n]+@", data):
                    raise ValueError(path)
                digest = hashlib.sha256(data).hexdigest()
                obj = ROOT / "objects" / digest[:2] / (digest + ".txt")
                obj.parent.mkdir(parents=True, exist_ok=True)
                obj.write_bytes(data)
                objects[oid] = digest
            files[path] = objects[oid]
    (ROOT / "branches.json").write_text(json.dumps(branches, indent=2, sort_keys=True)+"\n")
    (ROOT / "weights.tsv").write_text("branch\tcommit\tpath\tgit_blob\tbytes\n"+"\n".join(weights)+"\n")
    print(len(branches), len(objects), len(weights))


def restore(branch=None, dest=None):
    branches = json.loads((ROOT / "branches.json").read_text())
    if branch:
        branches = {branch: branches[branch]}
        dest.mkdir(parents=True, exist_ok=False)
    for item in branches.values():
        for path, digest in item["files"].items():
            data = (ROOT / "objects" / digest[:2] / (digest + ".txt")).read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(path)
            if branch:
                target = dest / path
                if not target.resolve().is_relative_to(dest.resolve()):
                    raise ValueError(path)
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as stream:
                    stream.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--restore", nargs=2, metavar=("BRANCH", "NEW_DIR"))
    args = parser.parse_args()
    if args.build:
        build()
    if args.restore:
        restore(args.restore[0], Path(args.restore[1]))
    else:
        restore()
