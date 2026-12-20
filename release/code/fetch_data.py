"""Download the two pinned research datasets into a local directory and verify all used files."""
import argparse
import ctypes as ct
import ctypes.util
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.error import URLError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
RAW = "https://raw.githubusercontent.com"
WHU = "6071f2909f5563ccb9bcd71317f5102eefe13e6f"
MFIF = "f0f0e0725e7d82fe91aa30eb6296d8241d26e4c9"
ARCHIVE_SHA = "ec6bb595a56ca1b4a36d4ac2081cadb915a9e4718d54391d05c9dbcb419ea413"
ARCHIVE_BYTES = 18169332
INVENTORIES = {"whu": ("validation_v1.json", "test_v1.json"),
               "mffw": ("external_test_v1.json",)}
FOLDERS = {"whu": "MFI-WHU", "mffw": "MFFW2"}


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(dataset):
    return [item for manifest in INVENTORIES[dataset]
            for scene in json.loads((HERE / "manifests" / manifest).read_text(encoding="utf-8"))
            for item in scene["files"]]


def verify(dataset, root):
    records = inventory(dataset)
    for item in records:
        file = root / item["path"]
        if not file.is_file():
            raise ValueError(f"缺少原图：{file}")
        if digest(file) != item["sha256"]:
            raise ValueError(f"原图 SHA-256 不匹配：{file}")
    return len(records)


def fetch(url, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(Request(url, headers={"User-Agent": "multifocus-course-release/1.0"}), timeout=30) as src:
        with output.open("xb") as dst:
            shutil.copyfileobj(src, dst)


def seven_zip():
    for name in ("7z", "7zz", "7za"):
        tool = shutil.which(name)
        if tool:
            return tool
    if os.name == "nt":
        for env in ("ProgramFiles", "ProgramFiles(x86)"):
            if os.environ.get(env):
                p = Path(os.environ[env]) / "7-Zip" / "7z.exe"
                if p.is_file():
                    return str(p)
    return None


def extract_with_libarchive(archive, dest):
    """Extract the verified RAR via libarchive; allow only files and folders."""
    name = ctypes.util.find_library("archive")
    if not name:
        raise RuntimeError("解压 RAR 需要 7-Zip、bsdtar 或系统 libarchive。")
    lib = ct.CDLL(name)
    v, p, n = ct.c_void_p, ct.c_char_p, ct.c_size_t
    specs = {
        "archive_read_new": ((), v),
        "archive_read_support_filter_all": ((v,), ct.c_int),
        "archive_read_support_format_all": ((v,), ct.c_int),
        "archive_read_open_filename": ((v, p, n), ct.c_int),
        "archive_read_next_header": ((v, ct.POINTER(v)), ct.c_int),
        "archive_entry_pathname": ((v,), p),
        "archive_entry_filetype": ((v,), ct.c_uint),
        "archive_read_data": ((v, v, n), ct.c_ssize_t),
        "archive_read_free": ((v,), ct.c_int),
    }
    for key, (args, result) in specs.items():
        fn = getattr(lib, key)
        fn.argtypes, fn.restype = args, result
    a = lib.archive_read_new()
    if not a:
        raise RuntimeError("无法初始化 libarchive。")
    try:
        lib.archive_read_support_filter_all(a)
        lib.archive_read_support_format_all(a)
        if lib.archive_read_open_filename(a, os.fsencode(archive), 65536) != 0:
            raise ValueError("无法打开 RAR。")
        entry, buf = v(), ct.create_string_buffer(65536)
        while True:
            status = lib.archive_read_next_header(a, ct.byref(entry))
            if status == 1:
                break
            if status != 0:
                raise ValueError(f"读取 RAR 目录失败，状态 {status}。")
            raw = lib.archive_entry_pathname(entry)
            if not raw:
                raise ValueError("RAR 中含空路径。")
            rel = Path(os.fsdecode(raw).replace("\\", "/"))
            target = (dest / rel).resolve()
            if rel.is_absolute() or ".." in rel.parts or not target.is_relative_to(dest.resolve()):
                raise ValueError("RAR 中含无效路径。")
            kind = lib.archive_entry_filetype(entry)
            if kind == 0o040000:
                target.mkdir(parents=True, exist_ok=True)
                continue
            if kind != 0o100000:
                raise ValueError("RAR 中含不支持的文件类型。")
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as dst:
                while True:
                    size = lib.archive_read_data(a, buf, len(buf))
                    if size < 0:
                        raise ValueError("解压 RAR 失败。")
                    if not size:
                        break
                    dst.write(buf.raw[:size])
    finally:
        lib.archive_read_free(a)


def extract_archive(archive, dest):
    # Do not extract arbitrary user-supplied archives: accept only the pinned file.
    if archive.stat().st_size != ARCHIVE_BYTES or digest(archive) != ARCHIVE_SHA:
        raise ValueError("MFI-WHU.rar 与固定版本的大小或 SHA-256 不一致，未解压。")
    dest.mkdir(parents=True)
    if tool := seven_zip():
        subprocess.run([tool, "x", str(archive), f"-o{dest}", "-y"], check=True)
    elif tool := shutil.which("bsdtar"):
        subprocess.run([tool, "-xf", str(archive), "-C", str(dest)], check=True)
    else:
        extract_with_libarchive(archive, dest)


def install(dataset, root, local_archive=None):
    dest = root / FOLDERS[dataset]
    if dest.exists():
        count = verify(dataset, root)
        print(f"{dataset}: 已存在并通过校验（{count} 张），跳过下载。")
        return count
    with tempfile.TemporaryDirectory(prefix=".focus-download-", dir=root) as tmp:
        stage = Path(tmp)
        if dataset == "whu":
            archive = local_archive or stage / "MFI-WHU.rar"
            if local_archive is None:
                print("下载固定版本 MFI-WHU.rar（约 18 MB）…", flush=True)
                fetch(f"{RAW}/HaoZhang1018/MFI-WHU/{WHU}/MFI-WHU.rar", archive)
            extract_archive(archive, stage / FOLDERS[dataset])
        else:
            records = inventory(dataset)
            print(f"下载 {len(records)} 张固定版本 MFFW 输入原图…", flush=True)
            def get_image(item):
                file = Path(item["path"])
                group = file.parent.name
                fetch(f"{RAW}/xingchenzhang/MFIF/{MFIF}/input/mffw_{group}/{file.name}", stage / file)

            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(get_image, records))
        count = verify(dataset, stage)
        if dest.exists():
            raise ValueError(f"目标目录已存在，未覆盖：{dest}")
        (stage / FOLDERS[dataset]).rename(dest)
    print(f"{dataset}: 校验通过（{count} 张）")
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("all", "whu", "mffw"), default="all")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--whu-archive", type=Path, help="已手工下载的固定版本 MFI-WHU.rar")
    args = p.parse_args()
    if args.whu_archive and (args.verify_only or args.dataset == "mffw"):
        p.error("--whu-archive 仅用于下载模式下安装 MFI-WHU。")
    root = args.data_root.expanduser().resolve()
    wanted = tuple(INVENTORIES) if args.dataset == "all" else (args.dataset,)
    try:
        if not args.verify_only:
            root.mkdir(parents=True, exist_ok=True)
        count = 0
        for dataset in wanted:
            count += (verify(dataset, root) if args.verify_only else
                      install(dataset, root, args.whu_archive.expanduser().resolve() if args.whu_archive else None))
        print(f"原图校验完成：{count} 张。数据只保存在本地。")
    except (OSError, ValueError, RuntimeError, URLError, subprocess.CalledProcessError) as e:
        p.exit(1, f"数据准备失败：{e}\n")


if __name__ == "__main__":
    main()
