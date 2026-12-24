"""data.txt içindeki Vikipedi maddelerinde bağımlılıksız başlık + BM25 araması."""

from __future__ import annotations

import gzip
import json
import math
import re
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
_V3 = ROOT / "data_v3"
DEFAULT_DATA = _V3 / "train.txt" if (_V3 / "train.txt").exists() else ROOT / "data.txt"
DEFAULT_TITLES = _V3 / "articles.jsonl"  # yalnızca başlık listesi (metin içermez)
DEFAULT_INDEX = ROOT / "checkpoints" / "retrieval_index.json.gz"
INDEX_VERSION = 2
LEAD_CHARS = 240
MAX_TEXT_CHARS = 700
STEM_LEN = 6
MIN_TITLE_COVERAGE = 0.5  # sorgu, başlık sözcüklerinin bunu aşan kısmını kapsamalı

STOPWORDS = frozenset(
    "nedir kimdir nerededir neresidir nerede nerdedir hakkında bilgi verir misin ver verebilir "
    "misiniz bir ve ile bu şu o ne kim neresi mi mı mu mü midir mıdır".split()
)
_FOLD = str.maketrans("ıçöüşğâîû", "icousgaiu")
_TITLE_QUESTION = re.compile(
    r"^Kullanıcı: (?:Bana )?(?P<title>.+?) (?:(?:nedir|kimdir|kim|nerede|nerededir)\?"
    r"|hakkında bilgi verir misin\?|hakkında bilgi ver\.|hakkında anlat\.|konusunu anlat\.)\s*$"
)
_GENERIC_TITLES = frozenset("sen ben biz siz bu şu o bunlar".split())
_DERIVED_TITLE = re.compile(
    r"^(?P<title>(?:[A-ZÇĞİÖŞÜ0-9][\w'’.-]*)(?: [A-ZÇĞİÖŞÜ0-9][\w'’.-]*){0,4})(?: \(|,)"
)
_PAREN = re.compile(r"\s*\([^)]*\)\s*$")


def turkish_lower(text: str) -> str:
    return text.replace("İ", "i").replace("I", "ı").lower()


def fold(text: str) -> str:
    """Büyük/küçük harf ve Türkçe aksan farklarını yok sayan anahtar."""
    return " ".join(re.findall(r"\w+", turkish_lower(text).translate(_FOLD)))


def stems(text: str) -> list[str]:
    return [token[:STEM_LEN] for token in fold(text).split() if token not in STOPWORDS]


def base_title(title: str) -> str:
    return _PAREN.sub("", title).strip() or title


@dataclass
class Hit:
    title: str
    text: str
    score: float
    how: str  # "title" | "bm25"


def iter_blocks(lines: Iterable[str]) -> Iterator[str]:
    """Boş satırla ayrılmış blokları üretir (büyük dosyalar için akış halinde)."""
    block: list[str] = []
    for line in lines:
        line = line.rstrip("\n")
        if line.strip():
            block.append(line)
        elif block:
            yield "\n".join(block)
            block = []
    if block:
        yield "\n".join(block)


def load_titles(path: Path | None) -> frozenset[str] | None:
    """articles.jsonl başlıklarını normalize anahtar kümesi olarak okur."""
    if path is None or not Path(path).exists():
        return None
    titles = set()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                titles.add(fold(json.loads(line)["title"]))
    return frozenset(titles)


def _rank(title: str, answer: str) -> tuple[bool, bool, bool, bool, int]:
    """Aynı başlığın birden çok kaydında: temiz başlık, büyük harfli, tanımla başlayan, uzunluk."""
    head = fold(base_title(title)).split()[:1]
    folded = fold(answer[:150])
    starts = bool(head) and folded.startswith(head[0])
    defines = bool(head) and head[0] in folded
    return title[:1].isalnum(), title != title.lower(), starts, defines, min(len(answer), 400)


def _trim(text: str) -> str:
    if len(text) <= MAX_TEXT_CHARS:
        return text
    return text[:MAX_TEXT_CHARS].rsplit(" ", 1)[0]


def parse_blocks(blocks: Iterable[str], titles: frozenset[str] | None = None) -> list[list[str]]:
    """[başlık, metin, tür] kayıtları; QA kayıtları düzyazıdan önceliklidir.

    `titles` verilirse düzyazı başlığı yalnızca bilinen madde başlıklarıyla sınırlanır.
    """
    qa: dict[str, list[str]] = {}
    prose: dict[str, list[str]] = {}
    for block in blocks:
        if block.startswith("Kullanıcı: "):
            question, _, rest = block.partition("\n")
            match = _TITLE_QUESTION.match(question)
            if match and rest.startswith("Alaz: ") and "\n" not in rest:
                answer = rest[len("Alaz: "):].strip()
                title = match.group("title").strip()
                if not answer or fold(title) in _GENERIC_TITLES:
                    continue
                key = fold(title)
                if key not in qa or _rank(title, answer) > _rank(*qa[key][:2]):
                    qa[key] = [title, answer, "qa"]
        else:
            match = _DERIVED_TITLE.match(block)
            if match and len(block) > 60:
                title = match.group("title")
                key = fold(title)
                if key not in prose and (titles is None or key in titles):
                    prose[key] = [title, block.split("\n")[0], "prose"]
    records = []
    for key, (title, answer, kind) in qa.items():
        if key in prose and title == title.lower():  # düzyazıdaki büyük harfli başlığı koru
            title = prose[key][0]
        records.append([title, _trim(answer), kind])
    records += [[t, _trim(x), k] for key, (t, x, k) in prose.items() if key not in qa]
    return records


def parse_corpus(text: str, titles: frozenset[str] | None = None) -> list[list[str]]:
    return parse_blocks(iter_blocks(text.splitlines()), titles)


class RetrievalIndex:
    def __init__(self, records: list[list[str]]):
        self.records = records
        self.by_fold: dict[str, list[int]] = {}
        self.by_base: dict[str, list[int]] = {}
        for doc_id, (title, _text, _kind) in enumerate(records):
            self.by_fold.setdefault(fold(title), []).append(doc_id)
            self.by_base.setdefault(fold(base_title(title)), []).append(doc_id)
        self._bm25_ready = False

    def _ensure_bm25(self) -> None:
        """BM25 yedeği yalnızca başlık eşleşmesi başarısız olunca (tembel) kurulur."""
        if self._bm25_ready:
            return
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.title_stems: list[frozenset[str]] = []
        self.lengths: list[int] = []
        for doc_id, (title, text, _kind) in enumerate(self.records):
            title_stems = stems(title)
            self.title_stems.append(frozenset(title_stems))
            terms = title_stems * 3 + stems(text[:LEAD_CHARS])
            self.lengths.append(len(terms))
            counts: dict[str, int] = {}
            for term in terms:
                counts[term] = counts.get(term, 0) + 1
            for term, count in counts.items():
                self.postings.setdefault(term, []).append((doc_id, count))
        self.avg_length = (sum(self.lengths) / len(self.lengths)) if self.lengths else 1.0
        self._bm25_ready = True

    # --- oluşturma / yükleme -------------------------------------------------
    @classmethod
    def build(cls, data_path: Path, titles_path: Path | None = None) -> "RetrievalIndex":
        with open(data_path, encoding="utf-8") as handle:
            return cls(parse_blocks(iter_blocks(handle), load_titles(titles_path)))

    def save(self, index_path: Path, sources: Iterable[Path | None] = ()) -> None:
        index_path = Path(index_path)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"version": INDEX_VERSION, "source": _source_signature(sources)}
        tmp = index_path.with_name(index_path.name + ".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as handle:
            json.dump({"meta": meta, "records": self.records}, handle, ensure_ascii=False)
        tmp.replace(index_path)

    @classmethod
    def load(cls, index_path: Path) -> "RetrievalIndex":
        with gzip.open(index_path, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
        if payload.get("meta", {}).get("version") != INDEX_VERSION:
            raise ValueError("Arama dizini sürümü uyumsuz.")
        return cls(payload["records"])

    # --- arama ----------------------------------------------------------------
    def lookup_title(self, query: str, base: bool = True) -> Hit | None:
        key = fold(query)
        if not key:
            return None
        ids = self.by_fold.get(key)
        if ids:
            wanted = turkish_lower(query.strip())
            best = min(ids, key=lambda i: (turkish_lower(self.records[i][0]) != wanted,
                                           not self.records[i][0][:1].isalnum()))
            return self._hit(best, 1.0, "title")
        ids = self.by_base.get(key) if base else None
        if ids and len({self.records[i][0] for i in ids}) == 1:
            return self._hit(ids[0], 0.9, "title")
        return None

    def bm25(self, query: str, limit: int = 5) -> list[tuple[int, float]]:
        self._ensure_bm25()
        n_docs = len(self.records)
        scores: dict[int, float] = {}
        for term in set(stems(query)):
            posting = self.postings.get(term, ())
            if not posting:
                continue
            idf = math.log(1 + (n_docs - len(posting) + 0.5) / (len(posting) + 0.5))
            for doc_id, tf in posting:
                norm = 1.5 * (0.25 + 0.75 * self.lengths[doc_id] / self.avg_length)
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * tf * 2.5 / (tf + norm)
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]

    def lookup_bm25(self, query: str) -> Hit | None:
        """BM25 sıralaması; yalnızca başlığı sorguyu yeterince kapsayan maddeler kabul edilir."""
        query_stems = set(stems(query))
        if not query_stems:
            return None
        for doc_id, score in self.bm25(query, limit=50):
            title_stems = self.title_stems[doc_id]
            if (query_stems <= title_stems and len(query_stems) / len(title_stems) > MIN_TITLE_COVERAGE
                    and self._tokens_agree(query, doc_id)):
                return self._hit(doc_id, score, "bm25")
        return None

    def _tokens_agree(self, query: str, doc_id: int) -> bool:
        """Kök ön eki çakışmalarını (zeynel-ler / zeynel-ezir) tam sözcük benzerliğiyle eler."""
        words = fold(self.records[doc_id][0]).split()
        for token in (t for t in fold(query).split() if t not in STOPWORDS):
            if not any(w.startswith(token) or token.startswith(w) for w in words if abs(len(w) - len(token)) <= 4):
                return False
        return True

    def search(self, queries: str | list[str], strict: bool = False) -> Hit | None:
        """Önce normalize başlık eşleşmesi, sonra BM25 yedeği. Birden çok varyant denenebilir.

        `strict=True`: yalnızca tam başlık eşleşmesi (parantezli ayrımsız ad ve BM25 yok).
        """
        variants = [queries] if isinstance(queries, str) else list(queries)
        for query in variants:
            hit = self.lookup_title(query, base=not strict)
            if hit:
                return hit
        if strict:
            return None
        for query in variants:
            hit = self.lookup_bm25(query)
            if hit:
                return hit
        return None

    def _hit(self, doc_id: int, score: float, how: str) -> Hit:
        title, text, _kind = self.records[doc_id]
        return Hit(title, text, score, how)


def _source_signature(paths: Iterable[Path | None]) -> dict[str, dict[str, int]]:
    signature = {}
    for path in paths:
        if path is not None and Path(path).exists():
            stat = Path(path).stat()
            signature[Path(path).name] = {"size": stat.st_size, "mtime": int(stat.st_mtime)}
    return signature


def default_titles(data_path: Path) -> Path | None:
    """Başlık listesi yalnızca varsayılan veriyle birlikte kullanılır."""
    return DEFAULT_TITLES if Path(data_path) == DEFAULT_DATA and DEFAULT_TITLES.exists() else None


def load_or_build(
    data_path: Path = DEFAULT_DATA, index_path: Path = DEFAULT_INDEX, titles_path: Path | None = None
) -> RetrievalIndex:
    """Dizini bir kez oluşturup diske kaydeder; kaynaklar değişmedikçe diskten yükler."""
    data_path, index_path = Path(data_path), Path(index_path)
    sources = [data_path, titles_path]
    if index_path.exists():
        try:
            with gzip.open(index_path, "rt", encoding="utf-8") as handle:
                stored = json.load(handle)["meta"]["source"]
            current = _source_signature(sources)
            if not data_path.exists() or current == stored:
                return RetrievalIndex.load(index_path)
        except (OSError, ValueError, KeyError, EOFError):
            pass
    if not data_path.exists():
        raise FileNotFoundError(f"Arama dizini ve veri dosyası bulunamadı: {data_path}")
    index = RetrievalIndex.build(data_path, titles_path)
    index.save(index_path, sources)
    return index


_ABBREVIATIONS = frozenset("dr prof doç st bkz vb vs vd yy mah cad sk no örn yak yaklaşık ca".split())


def first_sentences(text: str, max_sentences: int = 3, max_chars: int = 420) -> str:
    """Metnin ilk 1-3 cümlesini (kısaltma/baş harf noktalarında bölmeden) döndürür."""
    text = " ".join(text.split())
    ends: list[int] = []
    for match in re.finditer(r"[.!?]+(?=\s+\S)", text):
        word = re.findall(r"[\w’']+$", text[: match.start()])
        word = word[0] if word else ""
        if len(word) <= 2 or word.isdigit() or turkish_lower(word) in _ABBREVIATIONS:
            continue
        ends.append(match.end())
    ends.append(len(text))
    result = ""
    for count, end in enumerate(ends[:max_sentences], start=1):
        candidate = text[:end].strip()
        if count > 1 and len(candidate) > max_chars:
            break
        result = candidate
    if len(result) > max_chars + 80:
        cut = result[: max_chars + 80].rsplit(" ", 1)[0].rstrip(",;:")
        result = cut + "…"
    return result


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="*")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--index", default=str(DEFAULT_INDEX))
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args(argv)
    if args.rebuild and Path(args.index).exists():
        Path(args.index).unlink()
    index = load_or_build(Path(args.data), Path(args.index), default_titles(Path(args.data)))
    print(f"{len(index.records)} kayıt, dizin: {args.index}", file=sys.stderr)
    for query in args.query:
        hit = index.search(query)
        print(f"{query!r} -> {hit.title + ' [' + hit.how + ']: ' + first_sentences(hit.text) if hit else None}")


if __name__ == "__main__":
    main()
