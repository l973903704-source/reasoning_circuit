"""提供运行目录内的原子文件写入、逐条读取、指纹与可恢复日志。"""
import hashlib
import json
import os
import tempfile
from pathlib import Path


def canonical(value):
    """将可序列化对象转换成稳定的 JSON，用于派生种子和指纹。"""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    """计算配置或记录的 SHA256 指纹。"""
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def stable_seed(*parts):
    """从实验种子、题号与采样序号派生跨进程一致的非负整数。"""
    return int(fingerprint(parts)[:15], 16)


def file_hash(path):
    """流式计算文件指纹，用于校验跨阶段交付物。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1048576), b""):
            digest.update(part)
    return digest.hexdigest()


def read_json(path):
    """读取一个 UTF-8 JSON 文件。"""
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def rows(path):
    """按行读取 JSONL，保留原始记录顺序。"""
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def atomic_lines(path, lines):
    """将行写入相邻临时文件，全部落盘后原子替换正式文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            stream.writelines(lines)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def write_json(path, obj):
    """原子保存可读 JSON 产物。"""
    atomic_lines(path, [json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), "\n"])


def write_rows(path, records):
    """按顺序将记录原子导出为 JSONL 文件。"""
    atomic_lines(path, (canonical(record) + "\n" for record in records))
