"""核对归档原件，或把本次新增文件登记到清单。"""
import argparse
import csv
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

from project_paths import ARCHIVE

CATALOG = ARCHIVE / "清单.csv"
FIELDS = ["归档批次", "原相对路径", "归档路径", "字节数", "SHA256"]


def inventory():
    rows = {}
    for batch in sorted(p for p in ARCHIVE.iterdir() if p.is_dir()):
        for path in sorted(batch.rglob("*")):
            if path.is_dir() or path.name == ".DS_Store" or "__pycache__" in path.parts:
                continue
            if path.is_symlink():
                raise ValueError(f"归档需要文件本体：{path}")
            contents = path.read_bytes()
            key = path.relative_to(ARCHIVE).as_posix()
            rows[key] = [batch.name, path.relative_to(batch).as_posix(), key,
                         str(len(contents)), hashlib.sha256(contents).hexdigest()]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--add", action="store_true", help="登记新增原件，保留已有原件的校验值")
    args = parser.parse_args()
    rows = inventory()
    known = {}
    if CATALOG.exists():
        with CATALOG.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != FIELDS:
                raise SystemExit("归档清单列名有变化。")
            for row in reader:
                key = row["归档路径"]
                if key in known:
                    raise SystemExit(f"清单路径重复：{key}")
                known[key] = [row[field] for field in FIELDS]
    changed = [p for p in known if known[p] != rows.get(p)]
    if changed:
        raise SystemExit("已登记文件缺失或有变化：\n" + "\n".join(changed))
    added = sorted(rows.keys() - known.keys())
    if added and not args.add:
        raise SystemExit("文件尚未登记：\n" + "\n".join(added))
    if added:
        with NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="", dir=ARCHIVE,
                                prefix=".catalog-", delete=False) as f:
            writer = csv.writer(f)
            writer.writerow(FIELDS)
            writer.writerows(rows.values())
        Path(f.name).replace(CATALOG)
    print(f"已核对 {len(rows)} 个归档文件，本次新增 {len(added)} 个。")


if __name__ == "__main__":
    main()
