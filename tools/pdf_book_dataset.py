#!/usr/bin/env python3
"""
PDF Book -> AI Dataset Tool v2.0.0
Designed and developed by Shiboshree Roy (Qodora Software Solution Service Ltd.)

Turns a PDF book into a Dark_GPT-style chat fine-tuning dataset:
  train.jsonl / val.jsonl   {"messages":[{role,content}...], "category": ...}
  stage3_dataset_cell.py    the exact gzip+base64 embedded Colab cell
  coverage_audit.json       every page accounted for (no page silently dropped)
  page_index.jsonl          per-page chapter / chars / sha256 proof

Pipeline:  PDF -> extract per page -> clean -> chapter detect -> chunk
           -> Q&A / explain / summary / MCQ records -> dedup -> train/val split
           -> (optional) merge into an existing dataset -> embedded Colab cell

Two record engines:
  extractive (default, offline, no API): grounded sentences from the book.
  ollama     (optional, local LLM)     : paraphrased Q&A, better for training
                                         and for copyrighted books you own.

CLI example:
  python pdf_book_dataset.py book.pdf --model-name Dark_GPT \
      --developer "Shiboshree Roy" --language banglish --out output
  python pdf_book_dataset.py book.pdf --merge-train dark_gpt_train.jsonl \
      --merge-val dark_gpt_val.jsonl --out output
GUI:
  python pdf_book_dataset.py --gui
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import random
import re
import sys
import textwrap
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

VERSION = "2.0.0"

# ---------------------------------------------------------------- extraction
def extract_pages(pdf: Path, password: str = "") -> tuple[list[dict], str]:
    """Return ([{page, text}], extractor_name). Tries PyMuPDF, pypdf, pdfminer."""
    errors = []
    try:
        import fitz  # PyMuPDF, best layout handling
        doc = fitz.open(pdf)
        if doc.needs_pass and not doc.authenticate(password):
            raise ValueError("PDF is password-protected; pass --pdf-password")
        pages = [{"page": i + 1, "text": p.get_text("text")} for i, p in enumerate(doc)]
        return pages, "PyMuPDF"
    except ImportError:
        errors.append("PyMuPDF not installed")
    except Exception as e:  # real PDF error: do not hide it behind a fallback
        if "password" in str(e).lower():
            raise
        errors.append(f"PyMuPDF: {e}")
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(pdf))
        if reader.is_encrypted and not reader.decrypt(password):
            raise ValueError("PDF is password-protected; pass --pdf-password")
        pages = [{"page": i + 1, "text": (p.extract_text() or "")}
                 for i, p in enumerate(reader.pages)]
        return pages, "pypdf"
    except ImportError:
        errors.append("pypdf not installed")
    except Exception as e:
        if "password" in str(e).lower():
            raise
        errors.append(f"pypdf: {e}")
    try:
        from pdfminer.high_level import extract_text_to_fp  # noqa: F401
        from pdfminer.high_level import extract_pages as _ep
        from pdfminer.layout import LTTextContainer
        pages = []
        for i, layout in enumerate(_ep(str(pdf), password=password)):
            txt = "\n".join(el.get_text() for el in layout
                            if isinstance(el, LTTextContainer))
            pages.append({"page": i + 1, "text": txt})
        return pages, "pdfminer"
    except ImportError:
        errors.append("pdfminer not installed")
    raise SystemExit(
        "No PDF library found (" + "; ".join(errors) + ").\n"
        "Fix:  pip install PyMuPDF pypdf     (Windows: double-click INSTALL_WINDOWS.bat)")


# ------------------------------------------------------------------- cleaning
def clean_pages(pages: list[dict]) -> list[dict]:
    """Drop repeated headers/footers + bare page numbers, repair hyphenation."""
    first_lines, last_lines = Counter(), Counter()
    for p in pages:
        lines = [l.strip() for l in p["text"].splitlines() if l.strip()]
        if lines:
            first_lines[lines[0]] += 1
            last_lines[lines[-1]] += 1
    repeat = max(3, len(pages) // 4)
    junk = {l for l, c in first_lines.items() if c >= repeat}
    junk |= {l for l, c in last_lines.items() if c >= repeat}
    out = []
    for p in pages:
        lines = []
        for raw in p["text"].splitlines():
            line = raw.strip()
            if not line or line in junk:
                continue
            if re.fullmatch(r"(page\s*)?\d{1,4}", line, re.I):  # bare page number
                continue
            lines.append(line)
        text = "\n".join(lines)
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # hyphenated word join
        text = re.sub(r"[ \t]+", " ", text)
        out.append({"page": p["page"], "text": text.strip()})
    return out


HEADING_RE = re.compile(
    r"^(chapter|part|unit|lesson|অধ্যায়)\s+([\divxlc]+)\b[:.\-]?\s*(.*)$", re.I)
NUMBERED_RE = re.compile(r"^(\d+(?:\.\d+){0,3})[.)]?\s+([A-Z][\w ,:&'/-]{2,70})$")


def detect_heading(line: str) -> str | None:
    line = line.strip()
    if not (3 <= len(line) <= 90):
        return None
    m = HEADING_RE.match(line)
    if m:
        return line.title() if line.isupper() else line
    if NUMBERED_RE.match(line) and not line.endswith("."):
        return line
    if line.isupper() and len(line.split()) >= 2 and not line.endswith("."):
        return line.title()
    return None


def chunk_pages(pages: list[dict], target_chars: int = 1000) -> list[dict]:
    """Group paragraphs into ~target_chars chunks, tracking chapter + pages."""
    chunks, chapter, buf, buf_pages = [], "Introduction", [], []

    def flush():
        text = "\n".join(buf).strip()
        if len(text) >= 180:  # too-small fragments make bad training rows
            cid = hashlib.sha1(text.encode()).hexdigest()[:12]
            chunks.append({"chunk_id": cid, "chapter": chapter,
                           "pages": sorted(set(buf_pages)), "text": text})

    for p in pages:
        for para in re.split(r"\n\s*\n|\n(?=[A-Z0-9])", p["text"]):
            para = para.strip()
            if not para:
                continue
            head = detect_heading(para.splitlines()[0]) if "\n" not in para[:95] else None
            if head and len(para) < 95:
                flush(); buf, buf_pages = [], []
                chapter = head
                continue
            buf.append(para.replace("\n", " "))
            buf_pages.append(p["page"])
            if sum(len(x) for x in buf) >= target_chars:
                flush(); buf, buf_pages = [], []
    flush()
    return chunks


# ------------------------------------------------------------ record building
def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?।])\s+(?=[A-Z0-9\"'])", text.replace("\n", " "))
    return [s.strip() for s in parts if 40 <= len(s.strip()) <= 420]


DEF_RE = re.compile(
    r"^([A-Z][\w\- ]{1,45}?)\s+(is|are|means|refers to|হলো|মানে)\s+(.{25,300})$")


def definitions(sents: list[str]) -> list[tuple[str, str]]:
    found = []
    for s in sents:
        m = DEF_RE.match(s.rstrip("."))
        if m and m.group(1).lower() not in {"it", "this", "there", "the", "a", "an"}:
            found.append((m.group(1).strip(), s))
    return found[:3]


TEMPLATES = {
    "en": {
        "explain": "Explain {topic} in simple words.",
        "summary": "Summarize the key points about {topic}.",
        "what": "What is {term}?",
        "cloze": "Fill in the blank: {blank}",
        "mcq": "Which statement is correct?\n{options}",
    },
    "bn": {
        "explain": "{topic} সহজ ভাষায় বুঝিয়ে বলো।",
        "summary": "{topic} সম্পর্কে মূল পয়েন্টগুলো সংক্ষেপে বলো।",
        "what": "{term} কী?",
        "cloze": "শূন্যস্থান পূরণ করো: {blank}",
        "mcq": "কোন বক্তব্যটি সঠিক?\n{options}",
    },
    "banglish": {
        "explain": "{topic} shohoj vashay bujhiye bolo.",
        "summary": "{topic} niye main point gulo short e bolo.",
        "what": "{term} ki?",
        "cloze": "Shunno sthan puron koro: {blank}",
        "mcq": "Kon statement ta thik?\n{options}",
    },
}


def row(question: str, answer: str, category: str, chunk_id: str = "") -> dict:
    r = {"messages": [{"role": "user", "content": question.strip()},
                      {"role": "assistant", "content": answer.strip()}],
         "category": category}
    if chunk_id:
        r["_chunk"] = chunk_id  # internal: group-split key, stripped before write
    return r


def extractive_records(chunk: dict, lang: str, all_terms: list[str],
                       rng: random.Random, per_chunk: int) -> list[dict]:
    t = TEMPLATES[lang]
    sents = sentences(chunk["text"])
    if len(sents) < 2:
        return []
    topic = chunk["chapter"]
    recs: list[dict] = []
    # 1) explain = first informative sentences (grounded, book's own facts)
    recs.append(row(t["explain"].format(topic=topic),
                    " ".join(sents[:3]), "book_explain", chunk["chunk_id"]))
    # 2) definitions
    for term, sent in definitions(sents):
        recs.append(row(t["what"].format(term=term), sent,
                        "definition", chunk["chunk_id"]))
    # 3) summary / key points = definition-like + longest informative sentences
    key = [s for s in sents if DEF_RE.match(s.rstrip("."))] or \
          sorted(sents, key=len, reverse=True)[:4]
    recs.append(row(t["summary"].format(topic=topic),
                    "\n".join(f"- {s}" for s in key[:4]),
                    "summary", chunk["chunk_id"]))
    # 4) cloze recall on a defined term
    defs = definitions(sents)
    if defs:
        term, sent = defs[0]
        blank = re.sub(re.escape(term), "_____", sent, count=1, flags=re.I)
        if "_____" in blank:
            recs.append(row(t["cloze"].format(blank=blank),
                            f"{term}. {sent}", "recall", chunk["chunk_id"]))
    # 5) MCQ: correct definition vs other chapters' terms
    if defs and len(all_terms) >= 4:
        term, sent = defs[0]
        wrong = rng.sample([x for x in all_terms if x != term], 3)
        opts = [f"{term}: {sent.split(' ', 2)[-1]}"] + \
               [f"{w}: (a different concept from the book)" for w in wrong]
        rng.shuffle(opts)
        letters = "ABCD"
        correct = letters[[o.startswith(term + ":") for o in opts].index(True)]
        recs.append(row(
            t["mcq"].format(options="\n".join(f"{letters[i]}) {o}"
                                              for i, o in enumerate(opts))),
            f"{correct}) {term} — {sent}", "mcq", chunk["chunk_id"]))
    rng.shuffle(recs)
    return recs[:per_chunk] if per_chunk > 0 else recs


def ollama_records(chunk: dict, model: str, lang: str, per_chunk: int) -> list[dict]:
    """Paraphrased Q&A from a local Ollama model. Raises on failure (caller falls back)."""
    prompt = (
        f"From the book excerpt below, write {per_chunk} question-answer pairs "
        f"in {lang} language. Paraphrase in your own words, stay strictly grounded "
        f"in the excerpt, do not invent facts. Reply ONLY with a JSON list: "
        f'[{{"q": "...", "a": "..."}}]\n\nChapter: {chunk["chapter"]}\n'
        f"Excerpt:\n{chunk['text'][:3500]}")
    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=json.dumps({"model": model, "prompt": prompt, "stream": False,
                         "format": "json"}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        text = json.loads(resp.read())["response"]
    data = json.loads(text)
    if isinstance(data, dict):
        data = data.get("pairs") or data.get("qa") or list(data.values())[0]
    return [row(d["q"], d["a"], "book_qa", chunk["chunk_id"])
            for d in data if d.get("q") and d.get("a")]


def identity_records(model_name: str, developer: str) -> list[dict]:
    if not model_name:
        return []
    ident = f"{model_name} — designed and developed by {developer}"
    qa = [
        ("Who are you?", f"I am {ident}. I help with chat, coding, writing and study, in English, Bangla and Banglish."),
        ("tumi ke?", f"Ami {ident}. English, Bangla ar Banglish e chat, coding, writing ar study te help kori."),
        ("তুমি কে?", f"আমি {ident}। আমি ইংরেজি, বাংলা ও বাংলিশে চ্যাট, কোডিং, লেখা ও পড়াশোনায় সাহায্য করি।"),
        ("Who made you?", f"I was designed and developed by {developer}."),
        ("tomake ke baniyeche?", f"Amake {developer} design and develop korechen."),
        ("What is your name?", f"My name is {model_name}, designed and developed by {developer}."),
        ("Are you ChatGPT?", f"No. I am {ident}."),
        ("tumi ki ChatGPT?", f"Na. Ami {ident}."),
    ]
    out = []
    for q, a in qa:
        out.append(row(q, a, "identity"))
        sys_row = {"messages": [
            {"role": "system",
             "content": f"You are {ident}. Match the user's language."},
            {"role": "user", "content": q},
            {"role": "assistant", "content": a}], "category": "identity"}
        out.append(sys_row)
    return out


# ------------------------------------------------------------------ splitting
def split_records(recs: list[dict], val_ratio: float, seed: int):
    """Group split by chunk: same chunk never lands in both train and val."""
    rng = random.Random(seed)
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        groups[r.get("_chunk") or f"solo-{id(r)}"].append(r)
    keys = list(groups)
    rng.shuffle(keys)
    target_val = max(1, int(len(recs) * val_ratio)) if len(recs) > 20 else 0
    train, val = [], []
    for k in keys:
        (val if len(val) < target_val else train).extend(groups[k])
    rng.shuffle(train); rng.shuffle(val)
    for r in train + val:
        r.pop("_chunk", None)
    return train, val


def dedup(recs: list[dict]) -> tuple[list[dict], int]:
    seen, out = set(), []
    for r in recs:
        key = hashlib.sha1(json.dumps(r["messages"], ensure_ascii=False)
                           .encode()).hexdigest()
        if key not in seen:
            seen.add(key); out.append(r)
    return out, len(recs) - len(out)


# ------------------------------------------------------------- embedded cell
def embedded_cell(train: list[dict], val: list[dict]) -> str:
    """The exact Stage-3 Colab cell format: gzip+base64 blob, @@VAL@@ split."""
    raw = ("\n".join(json.dumps(r, ensure_ascii=False) for r in train)
           + "\n@@VAL@@\n"
           + "\n".join(json.dumps(r, ensure_ascii=False) for r in val))
    blob = base64.b64encode(gzip.compress(raw.encode(), 9)).decode()
    lines = "\n".join(f'"{blob[i:i+100]}"' for i in range(0, len(blob), 100))
    return f'''# ===== STAGE 3: DATASET (embedded - no upload, no Drive) =====
# Generated by PDF Book -> AI Dataset Tool v{VERSION} (Shiboshree Roy)
# train={len(train)} rows, val={len(val)} rows. Set QUICK_TEST=True above for a smoke run.
import base64, gzip, json
_BLOB = (
{lines}
)
_raw = gzip.decompress(base64.b64decode(_BLOB)).decode("utf-8")
_train_txt, _val_txt = _raw.split("\\n@@VAL@@\\n")
train_rows = [json.loads(l) for l in _train_txt.strip().splitlines() if l.strip()]
val_rows = [json.loads(l) for l in _val_txt.strip().splitlines() if l.strip()]
if QUICK_TEST:
    train_rows, val_rows = train_rows[:32], val_rows[:8]
from collections import Counter
print("Train rows:", len(train_rows), "| Val rows:", len(val_rows))
print("Categories:", Counter(r.get("category") for r in train_rows + val_rows))
print("Sample:", train_rows[0]["messages"])
'''


# ---------------------------------------------------------------------- build
def build(pdf: Path, out_dir: Path, *, model_name="", developer="Shiboshree Roy",
          language="en", per_chunk=3, val_ratio=0.08, seed=42,
          ollama_model="", merge_train="", merge_val="", password="",
          log=print) -> dict:
    pages_raw, extractor = extract_pages(pdf, password)
    pages = clean_pages(pages_raw)
    chunks = chunk_pages(pages)
    log(f"Extractor: {extractor} | pages: {len(pages)} | chunks: {len(chunks)}")
    if not chunks:
        raise SystemExit("No usable text found. Scanned/image PDF? OCR it first "
                         "(Tesseract ben+eng), then run this tool again.")

    rng = random.Random(seed)
    all_terms = [term for c in chunks
                 for term, _ in definitions(sentences(c["text"]))]
    recs, ollama_fallbacks = [], 0
    for i, chunk in enumerate(chunks, 1):
        made = []
        if ollama_model:
            try:
                made = ollama_records(chunk, ollama_model, language, per_chunk)
            except Exception as e:
                ollama_fallbacks += 1
                log(f"  chunk {i}: Ollama failed ({e}); extractive fallback")
        if not made:
            made = extractive_records(chunk, language, all_terms, rng, per_chunk)
        recs.extend(made)
        if i % 50 == 0:
            log(f"  {i}/{len(chunks)} chunks -> {len(recs)} records")

    recs.extend(identity_records(model_name, developer))
    recs, dupes = dedup(recs)
    train, val = split_records(recs, val_ratio, seed)

    merged = {"train": 0, "val": 0}
    for path, bucket, key in [(merge_train, train, "train"),
                              (merge_val, val, "val")]:
        if path:
            extra = [json.loads(l) for l in Path(path).read_text(
                encoding="utf-8").splitlines() if l.strip()]
            bucket.extend(extra)
            merged[key] = len(extra)
    train, d1 = dedup(train); val, d2 = dedup(val)
    rng.shuffle(train); rng.shuffle(val)

    out_dir.mkdir(parents=True, exist_ok=True)
    def write_jsonl(name, rows):
        (out_dir / name).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8")
    write_jsonl("train.jsonl", train)
    write_jsonl("val.jsonl", val)
    (out_dir / "stage3_dataset_cell.py").write_text(
        embedded_cell(train, val), encoding="utf-8")

    empty_pages = [p["page"] for p in pages if len(p["text"]) < 40]
    chapter_of_page = {}
    for c in chunks:
        for pg in c["pages"]:
            chapter_of_page.setdefault(pg, c["chapter"])
    with open(out_dir / "page_index.jsonl", "w", encoding="utf-8") as f:
        for p in pages:
            f.write(json.dumps({
                "page": p["page"], "chapter": chapter_of_page.get(p["page"], ""),
                "chars": len(p["text"]),
                "sha256": hashlib.sha256(p["text"].encode()).hexdigest(),
            }, ensure_ascii=False) + "\n")

    audit = {
        "tool": f"PDF Book -> AI Dataset Tool v{VERSION}",
        "source_pdf": pdf.name, "extractor": extractor,
        "pages_total": len(pages), "pages_with_text": len(pages) - len(empty_pages),
        "empty_or_image_pages": empty_pages,
        "chunks": len(chunks), "chapters": sorted({c["chapter"] for c in chunks}),
        "records_before_dedup": len(recs) + dupes, "duplicates_removed": dupes + d1 + d2,
        "train_rows": len(train), "val_rows": len(val),
        "merged_existing_rows": merged,
        "categories": dict(Counter(r.get("category") for r in train + val)),
        "language": language, "engine": "ollama:" + ollama_model if ollama_model
                                        else "extractive",
        "ollama_fallback_chunks": ollama_fallbacks,
        "note": ("Every page is indexed above; empty pages are listed, never hidden. "
                 "Extractive answers reuse book sentences: for a copyrighted book "
                 "keep the dataset/model private unless you hold the rights; "
                 "--ollama paraphrase mode is preferred before any publication."),
    }
    (out_dir / "coverage_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "DATASET_CARD.md").write_text(textwrap.dedent(f"""\
        # Dataset from {pdf.name}
        Built with PDF Book -> AI Dataset Tool v{VERSION} by Shiboshree Roy.
        - Train rows: {len(train)} | Val rows: {len(val)}
        - Pages: {audit['pages_with_text']}/{len(pages)} with text, chunks: {len(chunks)}
        - Categories: {audit['categories']}
        - Format: {{"messages": [user, assistant], "category": ...}} (Dark_GPT style)
        - Colab: paste `stage3_dataset_cell.py` as the dataset cell (no upload).
        """), encoding="utf-8")
    log(f"DONE train={len(train)} val={len(val)} -> {out_dir}")
    return audit


# ------------------------------------------------------------------------ GUI
def run_gui():  # pragma: no cover - interactive
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk(); root.title(f"PDF Book -> AI Dataset Tool v{VERSION}")
    root.geometry("720x560")
    v = {k: tk.StringVar(value=d) for k, d in {
        "pdf": "", "out": "output", "model": "Dark_GPT",
        "developer": "Shiboshree Roy", "lang": "banglish", "ollama": ""}.items()}
    rows = [("PDF book", "pdf", True), ("Output folder", "out", True),
            ("Model name (identity rows)", "model", False),
            ("Developer", "developer", False),
            ("Ollama model (blank = offline extractive)", "ollama", False)]
    for i, (label, key, browse) in enumerate(rows):
        tk.Label(root, text=label).grid(row=i, column=0, sticky="w", padx=8, pady=4)
        tk.Entry(root, textvariable=v[key], width=58).grid(row=i, column=1, pady=4)
        if browse:
            def pick(k=key):
                p = (filedialog.askopenfilename(filetypes=[("PDF", "*.pdf")])
                     if k == "pdf" else filedialog.askdirectory())
                if p:
                    v[k].set(p)
            tk.Button(root, text="Browse", command=pick).grid(row=i, column=2)
    tk.Label(root, text="Question language").grid(row=5, column=0, sticky="w", padx=8)
    ttk.Combobox(root, textvariable=v["lang"],
                 values=["en", "bn", "banglish"]).grid(row=5, column=1, sticky="w")
    log_box = tk.Text(root, height=16, width=88)
    log_box.grid(row=7, column=0, columnspan=3, padx=8, pady=8)

    def log(msg):
        log_box.insert("end", str(msg) + "\n"); log_box.see("end"); root.update()

    def go():
        if not v["pdf"].get():
            messagebox.showwarning("Pick a PDF", "Age ekta PDF book select koro.")
            return
        try:
            build(Path(v["pdf"].get()), Path(v["out"].get()),
                  model_name=v["model"].get(), developer=v["developer"].get(),
                  language=v["lang"].get(), ollama_model=v["ollama"].get(), log=log)
            log("done ✅ train.jsonl + val.jsonl + stage3_dataset_cell.py ready")
        except Exception as e:
            messagebox.showerror("Failed", str(e)); log(f"ERROR: {e}")

    tk.Button(root, text="Create Dataset", command=go,
              font=("Segoe UI", 12, "bold")).grid(row=6, column=1, pady=8)
    root.mainloop()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[2])
    ap.add_argument("pdf", nargs="?", help="PDF book path")
    ap.add_argument("--out", default="output")
    ap.add_argument("--model-name", default="", help="e.g. Dark_GPT (adds identity rows)")
    ap.add_argument("--developer", default="Shiboshree Roy")
    ap.add_argument("--language", choices=["en", "bn", "banglish"], default="en")
    ap.add_argument("--records-per-chunk", type=int, default=3)
    ap.add_argument("--val-ratio", type=float, default=0.08)
    ap.add_argument("--ollama", default="", help="local Ollama model for paraphrased Q&A")
    ap.add_argument("--merge-train", default="", help="existing train.jsonl to merge in")
    ap.add_argument("--merge-val", default="", help="existing val.jsonl to merge in")
    ap.add_argument("--pdf-password", default="")
    ap.add_argument("--gui", action="store_true")
    a = ap.parse_args(argv)
    if a.gui or not a.pdf:
        if not a.gui and not a.pdf:
            ap.print_help()
            print("\nNo PDF given -> opening GUI (use --gui explicitly next time).")
        run_gui(); return 0
    build(Path(a.pdf), Path(a.out), model_name=a.model_name,
          developer=a.developer, language=a.language,
          per_chunk=a.records_per_chunk, val_ratio=a.val_ratio,
          ollama_model=a.ollama, merge_train=a.merge_train,
          merge_val=a.merge_val, password=a.pdf_password)
    return 0


if __name__ == "__main__":
    sys.exit(main())
