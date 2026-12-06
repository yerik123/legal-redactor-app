#!/usr/bin/env python3
"""
本机模型实体识别桥接层
—————————————————————————————
legal-redactor 的 Web UI 只做规则识别，不调用模型。
本脚本在 UI 与 Ollama 之间架桥：把文书交给 qwen3:8b 识别实体，
产出官方格式的 entities.json，再交给 legal-redactor 执行脱敏。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

PROMPT = """你是法律文书脱敏助手。请从下面的文本中找出所有**需要脱敏的个人和机构信息**。

需要识别：
- 自然人姓名（原告、被告、第三人、法定代表人、代理人、证人等）
- 公司/机构/单位全称
- 详细地址（街道门牌号级别）
- 身份证号、手机号、银行账号、车牌号

不要识别：
- 法院名称、案号
- 法条编号（如"第八十七条"）
- 普通名词、职务名称

只输出 JSON 数组，不要任何解释。格式：
[{{"original": "张三", "category": "person"}}, {{"original": "北京某某公司", "category": "organization"}}]

category 只能是：person / organization / address

文本：
{text}"""


def call_ollama(base_url: str, model: str, text: str, timeout: int = 300) -> str:
    payload = {
        "model": model,
        "stream": False,
        # qwen3 是思考模型：关闭思考可大幅提速，且保证 content 非空
        "think": False,
        "options": {"temperature": 0, "num_predict": 2048},
        "messages": [{"role": "user", "content": PROMPT.format(text=text)}],
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read())
    if "error" in data:
        raise RuntimeError(data["error"])
    msg = data.get("message", {})
    content = msg.get("content", "") or ""
    # 部分版本把结果放在 thinking 里
    if not content.strip():
        content = msg.get("thinking", "") or ""
    return content


def parse_entities(raw: str, source_text: str) -> list[dict]:
    """从模型输出里抠出 JSON 数组，并过滤掉原文中不存在的项。"""
    m = re.search(r"\[.*\]", raw, re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    out, seen = [], set()
    for it in items:
        if not isinstance(it, dict):
            continue
        name = str(it.get("original", "")).strip()
        cat = str(it.get("category", "")).strip()
        if not name or cat not in {"person", "organization", "address"}:
            continue
        # 过滤幻觉：原文里必须真的有这个字符串
        if name not in source_text:
            continue
        if name in seen:
            continue
        seen.add(name)
        out.append({"original": name, "category": cat, "role": "party", "source": "ollama"})
    return out


def extract_text(path: Path) -> str:
    suf = path.suffix.lower()
    if suf == ".pdf":
        import pymupdf
        with pymupdf.open(str(path)) as doc:
            return "\n".join(p.get_text() for p in doc)
    if suf == ".docx":
        import docx
        return "\n".join(p.text for p in docx.Document(str(path)).paragraphs)
    return path.read_text(encoding="utf-8", errors="ignore")


def main() -> int:
    ap = argparse.ArgumentParser(description="用本机模型识别文书敏感实体")
    ap.add_argument("input", help="PDF / DOCX / TXT")
    ap.add_argument("-o", "--output", required=True, help="输出 entities.json")
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--base-url", default="http://127.0.0.1:11500")
    ap.add_argument("--chunk", type=int, default=1500, help="单次送入模型的最大字数")
    args = ap.parse_args()

    src = Path(args.input)
    if not src.is_file():
        print(f"错误：找不到文件 {src}", file=sys.stderr)
        return 1

    text = extract_text(src)
    if not text.strip():
        print("错误：文件没有可提取的文字（可能是扫描件，请先 OCR）", file=sys.stderr)
        return 1

    chunks = [text[i:i + args.chunk] for i in range(0, len(text), args.chunk)]
    all_entities: list[dict] = []
    for idx, chunk in enumerate(chunks, 1):
        print(f"[{idx}/{len(chunks)}] 模型识别中（{len(chunk)} 字）…", file=sys.stderr)
        try:
            raw = call_ollama(args.base_url, args.model, chunk)
        except Exception as exc:
            print(f"  模型调用失败：{exc}", file=sys.stderr)
            continue
        found = parse_entities(raw, text)
        all_entities.extend(found)
        print(f"  识别到 {len(found)} 项", file=sys.stderr)

    # 全局去重
    uniq: dict[str, dict] = {}
    for e in all_entities:
        uniq.setdefault(e["original"], e)

    out = {"entities": list(uniq.values())}
    Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"共 {len(uniq)} 个实体 → {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
