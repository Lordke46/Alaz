"""Alaz checkpoint'iyle kısa Türkçe sohbet REPL'i."""

from __future__ import annotations

import argparse
import re
from difflib import SequenceMatcher
import sys
from pathlib import Path

import torch

from alaz import load_checkpoint, resolve_device
from retrieval import DEFAULT_DATA, DEFAULT_INDEX, ROOT, default_titles, fold, first_sentences, load_or_build

HARD_STOPS = ("\nKullanıcı:", "\n\n")
ROLE_MARKER = re.compile(r"(?:^|\n)Alaz:[ \t]*")
UNSURE_NOTE = "(Emin değilim: bu yanıt modelin tahminidir, doğru olmayabilir.)"
NO_UNDERSTAND = "Bunu tam anlayamadım, bir konu adı yazar mısın?"
NON_TOPICS = frozenset("bu şu o bunlar şunlar ne sen ben biz siz bugün hava".split())
# Selamlaşma/sohbet sözcükleri: yalnızca bunlardan oluşan girdi aramaya gitmez, "emin değilim" notu almaz.
SMALLTALK = frozenset(fold(word) for word in
    "selam selamlar merhaba merhabalar günaydın iyi akşamlar geceler günler nasılsın nasılsınız naber "
    "nasıl gidiyor hey alo teşekkürler teşekkür ederim sağ ol sağol tamam evet hayır görüşürüz hoşça kal "
    "hoşçakal sen kimsin adın ne yapıyorsun yapabilirsin neler musun misin mısın yardım eder olur "
    "bana yardımcı hoş geldin sana kendini tanıt güle".split()
)
_TOPIC_PATTERNS = (
    re.compile(r"^(?P<t>.+?)\s+hakkında\b.*$", re.IGNORECASE),
    re.compile(r"^(?P<t>.+?)\s+(?:nedir|ne|kimdir|kim|nerededir|neresidir|neresi|neredir|nerdedir|nerede)$",
               re.IGNORECASE),
    re.compile(r"^(?P<t>.+?)\s+(?:konusunu\s+|konusunda\s+)?anlat(?:ır\s+mısın)?$", re.IGNORECASE),
    re.compile(r"^(?P<t>.+?)\s+bilgi\s+ver\w*(?:\s+m[ıiuü]sın)?$", re.IGNORECASE),
)
_LEAD_IN = re.compile(r"^(?:peki|bana|bir de|ayrıca|lütfen)\s+", re.IGNORECASE)


def filter_input(text: str, tokenizer) -> tuple[str, str]:
    stoi = getattr(tokenizer, "stoi", None)
    if stoi is None:  # BPE: sözlük dışı karakter kavramı yok
        return text, ""
    unknown = "".join(sorted(set(text) - set(stoi)))
    return "".join(char for char in text if char in stoi), unknown


def upper_first(word: str) -> str:
    """Türkçe büyük harf: i→İ, ı→I."""
    return {"i": "İ", "ı": "I"}.get(word[:1], word[:1].upper()) + word[1:]


def case_variants(text: str) -> list[str]:
    """Arama için özgün metin, ilk harfi büyük ve her sözcüğü büyük harfli varyantlar."""
    words = text.split()
    variants = [text, " ".join(upper_first(w) if i == 0 else w for i, w in enumerate(words)),
                " ".join(upper_first(w) for w in words)]
    return list(dict.fromkeys(variants))


def _clean(text: str) -> str:
    return _LEAD_IN.sub("", text.strip().rstrip("?!.… ").strip())


def extract_topic(text: str) -> str | None:
    """Bilgi sorusundan (nedir/kimdir/neresi/hakkında/anlat…) konu başlığını çıkarır."""
    text = _clean(text)
    for pattern in _TOPIC_PATTERNS:
        match = pattern.match(text)
        if match:
            topic = match.group("t").strip(" \"'“”‘’")
            key = fold(topic)
            if key and key not in NON_TOPICS and not key.startswith("bir "):
                return topic
    return None


def is_smalltalk(text: str) -> bool:
    """Girdi yalnızca selamlaşma/sohbet sözcüklerinden oluşuyorsa True."""
    words = fold(text).split()
    return bool(words) and all(word in SMALLTALK for word in words)


def format_prompt(history: list[tuple[str, str]], user: str, context: int, trailing_space: bool = True) -> str:
    """BPE'de `Alaz:` sonrası boşluk modelin üreteceği ' Sözcük' belirtecinin parçasıdır; eğitim
    metnindeki belirteçlemeyle eşleşmesi için `trailing_space=False` verilir."""
    suffix = "\nAlaz: " if trailing_space else "\nAlaz:"
    prefix = "Kullanıcı: "
    if context < len(prefix + suffix) + 1:
        raise ValueError("Sohbet biçimi için context çok kısa.")
    user = user[-(context - len(prefix + suffix)):]
    prompt = f"{prefix}{user}{suffix}"
    for question, answer in reversed(history[-4:]):
        turn = f"Kullanıcı: {question}\nAlaz: {answer}\n\n"
        if len(turn + prompt) > context:
            break
        prompt = turn + prompt
    return prompt


def cut_response(text: str, question: str | None = None) -> tuple[str, bool]:
    """Yanıtı '\\nKullanıcı:', boş satır ve '\\nAlaz:' sınırlarında keser.

    Soruyu tekrar eden parçalar (yalnızca sorunun sözcüklerinden oluşanlar dahil) atılır; sonraki 'Alaz:' parçası yanıt sayılır.
    """
    stopped = False
    positions = [position for position in (text.find(marker) for marker in HARD_STOPS) if position >= 0]
    if positions:
        text, stopped = text[:min(positions)], True
    segments = ROLE_MARKER.split(text)
    asked = fold(question) if question else None
    asked_words = set(asked.split()) if asked else set()
    for index, segment in enumerate(segments):
        complete = stopped or index < len(segments) - 1
        segment = segment.strip()
        if not segment:
            continue
        if asked and (fold(segment) == asked or (complete and set(fold(segment).split()) <= asked_words)):
            continue  # soru tekrarı (sözcükleri yalnızca sorudan oluşan yanıt dahil)
        if asked and not complete and asked.startswith(fold(segment)):
            return "", False  # soru tekrarı henüz yazılıyor olabilir
        return segment, complete
    return "", stopped


@torch.no_grad()
def respond(model, tokenizer, prompt: str, max_new_tokens=300, temperature=0.7, top_k=30,
            question: str | None = None) -> str:
    device = next(model.parameters()).device
    ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    new_ids: list[int] = []
    for _ in range(max_new_tokens):
        ids = model.generate(ids[:, -model.config.block_size:], 1, temperature, top_k)
        new_ids.append(ids[0, -1].item())
        answer, stopped = cut_response(tokenizer.decode(new_ids), question)
        if stopped:
            return answer
    return cut_response(tokenizer.decode(new_ids) + "\n\n", question)[0]


def default_checkpoint() -> str:
    for name in ("alaz-25m-v3.pt", "alaz-10m-v2.pt"):
        if (ROOT / "checkpoints" / name).exists():
            return str(ROOT / "checkpoints" / name)
    return str(ROOT / "checkpoints" / "alaz-10m-v2.pt")


def retrieve_answer(index, user: str) -> tuple[str, str] | None:
    """Girdiye iyi bir madde eşleşirse (ilk cümleler, başlık) döndürür.

    Soru kalıbı varsa (nedir/neresi/hakkında…) başlık + BM25 yedeği; kalıp yoksa ('ankara')
    yalnızca tam başlık eşleşmesi aranır. Selamlaşma/sohbet girdileri aranmaz.
    """
    if is_smalltalk(user):
        return None
    topic = extract_topic(user)
    if topic:
        hit = index.search(case_variants(topic))
    else:
        text = _clean(user)
        hit = index.search(case_variants(text), strict=True) if fold(text) else None
    if hit is None:
        return None
    return first_sentences(hit.text), hit.title


def _is_copy(answer: str, seen: list[str]) -> bool:
    """Önceki bir Alaz yanıtının (tek sözcük değişmiş olsa da) kopyası mı?"""
    key = fold(answer)
    return any(SequenceMatcher(None, key, old).ratio() >= 0.85 for old in seen)


def generate_reply(model, tokenizer, history: list[tuple[str, str]], user: str,
                   trailing_space: bool = True, **generation) -> str | None:
    """Model yanıtı; boş, soru tekrarı veya önceki bir Alaz yanıtının (yaklaşık) kopyasıysa geçmişsiz yeniden üretir.

    İkinci denemede de kullanılabilir yanıt çıkmazsa None döner.
    """
    seen = [fold(answer) for _, answer in history]
    for attempt_history in (history, []):
        prompt = format_prompt(attempt_history, user, model.config.block_size, trailing_space)
        answer = respond(model, tokenizer, prompt, question=user, **generation)
        if answer and not _is_copy(answer, seen):
            return answer
    return None


def chat_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=default_checkpoint())
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--retrieval", action=argparse.BooleanOptionalAction, default=True,
                        help="Bilgi sorularını data.txt'deki Vikipedi maddelerinden yanıtla.")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--index", default=str(DEFAULT_INDEX))
    args = parser.parse_args(argv)
    try:
        if args.max_new_tokens <= 0 or args.top_k <= 0 or not 0 < args.temperature < float("inf"):
            raise ValueError("Üretim seçenekleri pozitif ve sıcaklık sonlu olmalı.")
        torch.manual_seed(args.seed)
        model, tokenizer, metadata = load_checkpoint(args.checkpoint, resolve_device(args.device))
        stoi = getattr(tokenizer, "stoi", None)
        if stoi is not None and set("Kullanıcı: \nAlaz:") - set(stoi):
            raise ValueError("Checkpoint sözlüğü sohbet biçiminin karakterlerini içermiyor.")
        index = None
        if args.retrieval:
            try:
                index = load_or_build(Path(args.data), Path(args.index), default_titles(Path(args.data)))
            except (OSError, ValueError) as exc:
                print(f"Uyarı: arama kapalı ({exc}).", file=sys.stderr)
        name = metadata.get("model_name", Path(args.checkpoint).stem)
        print(f"{name} — bitirmek için çıkış yazın.", flush=True)
        history: list[tuple[str, str]] = []
        while True:
            try:
                raw = input("Kullanıcı: ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if raw.strip().casefold() in ("çıkış", "cikis", "exit"):
                break
            user, unknown = filter_input(raw, tokenizer)
            if unknown:
                print(f"Uyarı: sözlük dışındaki karakterler atlandı: {unknown!r}", file=sys.stderr)
            if not user.strip():
                continue
            # Satır sonları kullanıcı girdisinin rol etiketleri üretmesini önler.
            user = " ".join(user.split())
            found = retrieve_answer(index, " ".join(raw.split())) if index else None
            if found:
                answer, title = found
                print(f"Alaz: {answer} (Kaynak: Vikipedi — {title})", flush=True)
            else:
                answer = generate_reply(model, tokenizer, history, user, trailing_space=stoi is not None,
                                        max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                                        top_k=args.top_k)
                if answer is None:
                    print(f"Alaz: {NO_UNDERSTAND}", flush=True)
                    continue
                note = f" {UNSURE_NOTE}" if index and not is_smalltalk(user) else ""
                print(f"Alaz: {answer}{note}", flush=True)
            history = (history + [(user, answer)])[-4:]
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    chat_main()
