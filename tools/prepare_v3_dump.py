"""Tek Wikimedia XML dump'ını temizle; çalıştırma: python -I tools/prepare_v3_dump.py.

Ham XML yalnızca metin olarak okunur. API veya paralel indirme kullanılmaz.
"""
from __future__ import annotations

import argparse
import bz2
import hashlib
import importlib.util
import json
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, unquote_plus
from xml.etree import ElementTree as ET

# -I altında yalnızca bu güvenilir araç dizinindeki mevcut temizleyiciyi yükle.
_spec = importlib.util.spec_from_file_location("alaz_trwiki_cleaner", Path(__file__).with_name("prepare_trwiki.py"))
_cleaner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cleaner)

DUMP_URL = "https://dumps.wikimedia.org/trwiki/latest/trwiki-latest-pages-articles.xml.bz2"


class GrowingReader:
    """Tek seri indirme sürerken gelen byte'ları bekleyerek oku."""
    def __init__(self, path: Path, expected_bytes: int, deadline: float):
        self.path = path
        self.handle = path.open("rb")
        self.expected_bytes = expected_bytes
        self.deadline = deadline

    def read(self, size=-1):
        while True:
            value = self.handle.read(size)
            if value or self.path.stat().st_size >= self.expected_bytes:
                return value
            if time.monotonic() > self.deadline:
                raise TimeoutError("Dump bekleme süresi doldu.")
            time.sleep(1)

    def close(self):
        self.handle.close()


def turkish_lower(text: str) -> str:
    return text.translate(str.maketrans("Iİ", "ıi")).lower()


def article_questions(title: str, lead: str) -> list[str]:
    """Kişi/yer kalıplarını giriş metnine göre seç, küçük harfleri de ekle."""
    questions = [f"{title} nedir?", f"{title} hakkında bilgi ver.",
                 f"{title} hakkında kısa bilgi verir misin?", f"Bana {title} konusunu anlat."]
    if re.search(r"\(d\.|\bdoğumlu\b|\byazar(?:dır)?\b|\bsiyasetçi\b|\bşair\b|\boyuncu\b|\bfutbolcu\b", lead, re.I):
        questions += [f"{title} kimdir?", f"{title} kim?"]
    if re.search(r"\bşehir|\bilçe|\bköy|\bülke|\bbaşkent|\bnehir|\bgöl|\bdağ|\bcoğraf", lead, re.I):
        questions += [f"{title} nerededir?", f"{title} nerede?"]
    return list(dict.fromkeys(questions + [turkish_lower(q) for q in questions]))


def lead_answer(paragraph: str, sentences: int) -> str:
    # d./ö./Dr./Prof. gibi kısaltmalardan ve ondalıklardan sonra bölme.
    protected = re.sub(r"\b(?:d|ö|Dr|Prof|Doç|MÖ|MS)\.", lambda m: m[0].replace(".", "\x00"), paragraph)
    chunks = re.split(r"(?<=[.!?])\s+(?=[A-ZÇĞİÖŞÜ0-9])", protected)
    return " ".join(chunks[:sentences]).replace("\x00", ".").strip()


def legacy_dialogues(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return [match[0].strip() + "\n\n" for match in re.finditer(
        r"(?m)^Kullanıcı: [^\n]+\nAlaz: [^\n]+(?:\n(?!Kullanıcı:|\s*$)[^\n]+)*", text)]


def prepare(dump: Path, output: Path, legacy: Path, sources: Path,
            target_mb: float = 360, ratio: float = 0.20, max_minutes: float = 45,
            expected_bytes: int | None = None) -> dict:
    if not sys.flags.isolated:
        raise ValueError("Ham veriyi okuyan aracı python -I ile çalıştırın.")
    repo = Path(__file__).resolve().parents[1]
    if dump.resolve().is_relative_to(repo) or dump.resolve().is_relative_to(legacy.parent.resolve()):
        raise ValueError("Ham dump repo dışında olmalı.")
    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(1337)
    start = time.monotonic()
    target = int(target_mb * 1_000_000)
    totals = {"train": 0, "val": 0}
    candidates = {"train": [], "val": []}
    article_count = {"train": 0, "val": 0}
    seen = set()
    old_titles = set(unquote_plus(title) for title in re.findall(r"[?&]title=([^&\s)]+)", sources.read_text(encoding="utf-8")))
    manifest = output / "articles.jsonl"
    handles = {name: (output / f"{name}.txt").open("w", encoding="utf-8") for name in totals}
    namespace = ""
    pages_seen = 0
    raw = GrowingReader(dump, expected_bytes, start + max_minutes * 60) if expected_bytes else dump
    try:
        with bz2.open(raw, "rb") as stream, manifest.open("w", encoding="utf-8") as attribution:
            events = ET.iterparse(stream, events=("start", "end"))
            _, root = next(events)
            namespace = root.tag.split("}")[0] + "}" if "}" in root.tag else ""
            for event, element in events:
                if event != "end" or element.tag != namespace + "page":
                    continue
                pages_seen += 1
                title = element.findtext(namespace + "title", "")
                pageid = element.findtext(namespace + "id", "0")
                revision = element.find(namespace + "revision")
                text = revision.findtext(namespace + "text", "") if revision is not None else ""
                ns = element.findtext(namespace + "ns", "1")
                redirected = element.find(namespace + "redirect") is not None
                revisionid = revision.findtext(namespace + "id", "0") if revision is not None else "0"
                root.clear()
                if ns != "0" or redirected or len(text) > 2_000_000 or "(anlam ayrımı)" in title.lower():
                    continue
                if _cleaner.DELETION_MARKERS.search(text[:3000]):
                    continue
                paragraphs = _cleaner.clean_article_text(text)
                accepted = []
                for paragraph in paragraphs:
                    key = hashlib.blake2b(paragraph.encode("utf-8"), digest_size=12).digest()
                    if key not in seen:
                        seen.add(key)
                        accepted.append(paragraph)
                if not accepted:
                    continue
                bucket = int(hashlib.blake2b(pageid.encode(), digest_size=4).hexdigest(), 16) % 100
                split = "val" if bucket < 2 and title not in old_titles else "train"
                prose = "\n\n".join(accepted) + "\n\n"
                handles[split].write(prose)
                totals[split] += len(prose.encode("utf-8"))
                article_count[split] += 1
                url = "https://tr.wikipedia.org/w/index.php?title=" + quote(title, safe="")
                attribution.write(json.dumps({"title": title, "pageid": int(pageid),
                    "revision": int(revisionid), "split": split,
                    "source": url + "&oldid=" + revisionid, "history": url + "&action=history"}, ensure_ascii=False) + "\n")
                if set(title) <= _cleaner.ALLOWED_CHARS:
                    # İki farklı kalıp/madde: geniş başlık kapsamı, 1–3 giriş cümlesi.
                    answer = lead_answer(accepted[0], rng.randint(1, 3))
                    questions = article_questions(title, answer)
                    for question in rng.sample(questions, min(2, len(questions))):
                        candidates[split].append(_cleaner.dialogue(question, answer))
                if sum(totals.values()) >= target or time.monotonic() - start >= max_minutes * 60:
                    break
    except TimeoutError:
        # Bekleme sınırında tamamlanmış maddelerden kullanılabilir korpus çıkar.
        if sum(totals.values()) < 1_000_000:
            raise
    finally:
        for handle in handles.values():
            handle.close()
        if expected_bytes:
            raw.close()

    original_dialogues = legacy_dialogues(legacy)
    hand = [_cleaner.dialogue(question, answer) for question, answer in _cleaner.HAND_DIALOGUES]
    hand += [_cleaner.dialogue(turkish_lower(question), answer) for question, answer in _cleaner.HAND_DIALOGUES]
    stats = {}
    for split in ("train", "val"):
        budget = int(totals[split] * ratio / (1 - ratio))
        selected = list(original_dialogues) if split == "train" else []
        used = sum(len(item.encode("utf-8")) for item in selected)
        if split == "train":
            hand_bytes = sum(len(item.encode("utf-8")) for item in hand)
            repeats = max(1, int(budget * 0.08 / hand_bytes))
            selected.extend(hand * repeats)
            used += repeats * hand_bytes
        qa = list(dict.fromkeys(candidates[split]))
        rng.shuffle(qa)
        for item in qa:
            size = len(item.encode("utf-8"))
            if used + size <= budget:
                selected.append(item)
                used += size
        # Küçük fixture veya kısa dump'ta da çalışır; üretimde hedefe yakınlık raporlanır.
        rng.shuffle(selected)
        with (output / f"{split}.txt").open("a", encoding="utf-8") as handle:
            handle.writelines(selected)
        stats[split] = {"prose_bytes": totals[split], "dialogue_bytes": used,
                        "bytes": totals[split] + used, "dialogue_ratio": used / max(1, totals[split] + used),
                        "articles": article_count[split], "dialogues": len(selected)}
    summary = {"dump_url": DUMP_URL, "dump_bytes": expected_bytes or dump.stat().st_size,
               "access_date_utc": datetime.now(timezone.utc).isoformat(),
               "license": "CC BY-SA 4.0", "raw_dir": str(dump.parent.resolve()),
               "pages_seen": pages_seen, "legacy_dialogues_preserved": len(original_dialogues),
               "hand_dialogues": len(hand), "cleaning_seconds": time.monotonic() - start,
               "target_prose_bytes": target, "prose_bytes": sum(totals.values()),
               "bytes": sum(item["bytes"] for item in stats.values()), "splits": stats}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data_v3"))
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--target-mb", type=float, default=360)
    parser.add_argument("--dialogue-ratio", type=float, default=0.20)
    parser.add_argument("--max-minutes", type=float, default=45)
    parser.add_argument("--expected-bytes", type=int, default=None, help="seri indirme sürerken byte'ları bekleyerek oku")
    args = parser.parse_args()
    result = prepare(args.dump, args.out, args.legacy, args.sources, args.target_mb, args.dialogue_ratio, args.max_minutes, args.expected_bytes)
    print(f"Veri: {result['bytes']:,} byte | düzyazı {result['prose_bytes']:,} | madde {sum(s['articles'] for s in result['splits'].values()):,} | süre {result['cleaning_seconds']:.1f} sn", flush=True)


if __name__ == "__main__":
    main()
