"""Compare materialized files against the frozen manifest before training."""
from hashlib import sha256
import json
from pathlib import Path
import yaml
from .home import CONFIG


def verify(folder,splits=("train","val")):
    config = yaml.safe_load((folder/"detect.yaml").read_text())
    if config!=CONFIG:
        raise ValueError("unexpected dataset paths or class mapping")
    expected, groups, hashes = set(), {}, {}
    for line in (folder/"manifest.jsonl").read_text().splitlines():
        row = json.loads(line)
        rel = Path(row["path"])
        split = rel.parts[0]
        for field,index in (("group",groups),("sha256",hashes)):
            if index.setdefault(row[field],split)!=split:
                raise ValueError(f"leak: {rel}")
        if split not in splits:
            continue
        img = folder/"images"/rel
        data = img.read_bytes()
        if sha256(data).hexdigest()!=row["sha256"]:
            raise ValueError(f"unexpected image change: {img}")
        txt = (folder/"labels"/rel).with_suffix(".txt")
        if txt.read_text()!="".join(" ".join(map(str,b))+"\n" for b in row["boxes"]):
            raise ValueError(f"unexpected label change: {txt}")
        expected.add(img)
    actual = {p for k in splits for p in (folder/"images"/k).rglob("*") if p.is_file() and p.suffix.lower() not in (".cache",)}
    if expected!=actual or not expected:
        raise ValueError("missing or extra images")
    return len(expected)
