"""Türkçe Vikipedi'nin düz metin API çıktısından karakter korpusu hazırlar.

Bu araç ağ kullanan tek Alaz bileşenidir. Ham API yanıtlarını yeni ve boş bir
dizinde saklar; alaz.py, train.py ve generate.py ağ erişimi yapmaz.
"""

from __future__ import annotations

import argparse
import html
import json
import random
import re
import string
import ssl
import tempfile
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, unquote_plus
from urllib.request import Request, urlopen


API_URL = "https://tr.wikipedia.org/w/api.php"
USER_AGENT = "Alaz-10M-v2/2.0 (hobby project; https://github.com/Lordke46/Alaz)"
DEFAULT_TARGET_MB = 5.0
MIN_TARGET_MB = 2.0
MAX_TARGET_MB = 20.0
REQUEST_DELAY_SECONDS = 1.0
RETRY_LIMIT = 6
REQUEST_TIMEOUT_SECONDS = 40
PARAGRAPH_MIN_CHARS = 40
PAGE_BATCH_SIZE = 50

# 142 karakterlik izin listesi: ASCII/Türkçe harfler, yaygın Latin aksanları,
# rakamlar, temel noktalama, boşluklar ve birkaç tipografik işaret.
_latin_extra = "áàäãåéèêëíìóòöõúùüýÿñßÁÀÄÃÅÉÈÊËÍÌÓÒÖÕÚÙÜÝŸÑ"
ALLOWED_CHARS = frozenset(
    string.ascii_letters
    + "çğıİöşüÇĞIİÖŞÜ"
    + _latin_extra
    + string.digits
    + " .,;:!?-—–'’\"“”()[]/%&+*=…\\\n\t"
)

STOP_SECTIONS = {
    "ayrica bakiniz",
    "dis baglantilar",
    "kaynakca",
    "kaynakca ve notlar",
    "kaynaklar",
    "notlar",
    "dipnotlar",
    "bibliyografya",
    "ileri okuma",
    "kaynakca ve dis baglantilar",
}
DELETION_MARKERS = re.compile(
    r"silinmeye aday|silinmesi önerilen|hızlı sil(?:me|inecek)|"
    r"silinmeye aday gösteril|silinmesi için aday",
    re.IGNORECASE,
)


def _normalize_heading(value: str) -> str:
    """Türkçe bölüm başlıklarını işaretlerden arındırıp karşılaştırır."""
    value = re.sub(r"^\s*=+|=+\s*$", "", value).strip().lower()
    # Yalnızca başlık karşılaştırmasında aksan sadeleştir; korpus değişmez.
    value = "".join(
        char
        for char in unicodedata.normalize("NFD", value)
        if unicodedata.category(char) != "Mn"
    )
    value = value.replace("ı", "i")
    return re.sub(r"\s+", " ", value)


def strip_wikitext(text: str) -> str:
    """Küçük, bağımlılıksız temizleyici; API zaten düz metin döndürür."""
    text = html.unescape(text)
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)
    text = re.sub(r"<ref\b[^>]*>.*?</ref\s*>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<ref\b[^>]*/\s*>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<references\b[^>]*/?\s*>", " ", text, flags=re.IGNORECASE)
    for tag in ("table", "ul", "ol", "dl", "gallery"):
        text = re.sub(
            rf"<{tag}\b[^>]*>.*?</{tag}\s*>",
            " ",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)

    # İç içe şablonların önce en içtekini kaldırıp sonrakini ortaya çıkarmasına izin ver.
    for _ in range(30):
        simplified = re.sub(r"\{\{[^{}]*\}\}", " ", text)
        if simplified == text:
            break
        text = simplified

    cleaned_lines: list[str] = []
    in_table = False
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("{|"):
            in_table = True
            continue
        if in_table:
            if stripped.startswith("|}"):
                in_table = False
            continue
        if re.match(r"\s*\[\[(?:Kategori|Category|Dosya|File|Resim|Image):", line, re.I):
            continue
        cleaned_lines.append(line)
    text = "\n".join(cleaned_lines)

    text = re.sub(r"<[^>]+>", " ", text)

    def wiki_link(match: re.Match[str]) -> str:
        contents = match.group(1).strip()
        target = contents.split("|", 1)[0].strip()
        if target.lower().startswith(("kategori:", "category:", "dosya:", "file:", "resim:", "image:")):
            return " "
        label = contents.split("|", 1)[-1] if "|" in contents else target
        return label.split("#", 1)[0].strip() or " "

    text = re.sub(r"\[\[([^\]]+)\]\]", wiki_link, text)
    # İç içe/geçersiz bağlantı işaretleri yukarıdaki basit eşleşmeden kaçabilir.
    text = re.sub(r"\[\[|\]\]", " ", text)
    text = re.sub(r"\[(?:https?://\S+)(?:\s+([^\]]+))?\]", lambda m: m.group(1) or " ", text)
    text = re.sub(r"'{2,5}", "", text)
    text = re.sub(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]", "", text)
    text = re.sub(r"\[(?:kaynak belirtilmeli|citation needed)\]", "", text, flags=re.I)
    return text.replace("\r\n", "\n").replace("\r", "\n")


def clean_article_text(text: str) -> list[str]:
    """İşaretlemeyi, kaynak bölümlerini ve kısa/listeli paragrafları ayıklar."""
    cleaned = strip_wikitext(text)
    accepted: list[str] = []

    # API plaintext çıktısı ve örnek wikitext ikisi de bölüm başlığını taşıyabilir.
    body_lines: list[str] = []
    for line in cleaned.splitlines():
        stripped = line.strip()
        if not stripped:
            body_lines.append("")
            continue
        if stripped.startswith("=") and stripped.endswith("="):
            heading = _normalize_heading(stripped)
            if heading in STOP_SECTIONS:
                break
            continue
        plain_heading = _normalize_heading(stripped)
        if plain_heading in STOP_SECTIONS:
            break
        # MediaWiki'de iki nokta ile başlayan satırlar girintili listelerdir;
        # çoğu ana metindeki istatistik/açıklama bloklarından gelir.
        if re.match(r"^\s*(?:\*+|#+|;|:+|•|→)\s*", stripped):
            continue
        body_lines.append(stripped)

    # Tek satır aralıkları wikitext'te çoğunlukla aynı paragrafın devamıdır.
    blocks = re.split(r"\n\s*\n+", "\n".join(body_lines))
    seen: set[str] = set()
    for block in blocks:
        paragraph = re.sub(r"\s+", " ", block).strip()
        paragraph = re.sub(r"\s+([,.;:!?])", r"\1", paragraph)
        if len(paragraph) < PARAGRAPH_MIN_CHARS:
            continue
        if not re.search(r"[A-Za-zÇĞİÖŞÜçğıöşü]", paragraph):
            continue
        if any(char not in ALLOWED_CHARS for char in paragraph):
            continue
        if paragraph in seen:
            continue
        seen.add(paragraph)
        accepted.append(paragraph)
    return accepted


def is_rejected_page(page: dict[str, Any]) -> bool:
    """Yönlendirme, anlam ayrımı ve silinme işaretli maddeleri dışarıda bırakır."""
    if page.get("redirect"):
        return True
    title = str(page.get("title", ""))
    if "(anlam ayrımı)" in title.lower():
        return True
    pageprops = page.get("pageprops") or {}
    if "disambiguation" in pageprops:
        return True
    extract = page_wikitext(page)
    if DELETION_MARKERS.search(extract[:3000]):
        return True
    for category in page.get("categories") or []:
        category_title = str(category.get("title", ""))
        if re.search(r"silinmeye aday|hızlı sil|silinmesi önerilen|silinmeyecek", category_title, re.I):
            return True
    return False


def page_wikitext(page: dict[str, Any]) -> str:
    """API revisions yanıtından güvenilmez wikitext gövdesini alır."""
    revisions = page.get("revisions") or []
    if not revisions:
        return ""
    revision = revisions[0]
    main_slot = (revision.get("slots") or {}).get("main") or {}
    return str(main_slot.get("content", main_slot.get("*", "")))


def create_raw_directory(raw_dir: str | Path | None, repo_root: Path) -> Path:
    """Ham yanıtları repo dışında, var olmayan bir dizinde tutar."""
    if raw_dir is None:
        created = Path(tempfile.mkdtemp(prefix="alaz-trwiki-raw-"))
        result = created.resolve()
    else:
        result = Path(raw_dir).expanduser().resolve()
        try:
            result.relative_to(repo_root.resolve())
        except ValueError:
            pass
        else:
            raise ValueError("Ham veri dizini depo dışında olmalı (ör. /tmp/alaz-trwiki-raw-1).")
        if result.exists():
            raise FileExistsError(f"Ham veri dizini zaten var; yeni ve boş bir yol seçin: {result}")
        result.parent.mkdir(parents=True, exist_ok=True)
        result.mkdir(mode=0o700)
    try:
        result.relative_to(repo_root.resolve())
    except ValueError:
        return result
    raise ValueError("Ham veri dizini depo dışında olmalı (ör. /tmp/alaz-trwiki-raw-1).")


class WikimediaApi:
    """Sıralı istek, açıklayıcı User-Agent ve 429/5xx geri çekilmesi."""

    def __init__(self, raw_dir: Path, delay: float = REQUEST_DELAY_SECONDS):
        self.raw_dir = raw_dir
        self.delay = delay
        self.request_count = 0
        self.retry_count = 0
        self.success_count = 0
        self.ssl_context = _trusted_ssl_context()

    def get_json(self, params: dict[str, Any]) -> dict[str, Any]:
        query = urlencode(params)
        request = Request(
            f"{API_URL}?{query}",
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        )
        for attempt in range(RETRY_LIMIT):
            self.request_count += 1
            try:
                with urlopen(
                    request, timeout=REQUEST_TIMEOUT_SECONDS, context=self.ssl_context
                ) as response:
                    raw = response.read()
                raw_path = self.raw_dir / f"api-{self.request_count:05d}.raw.json"
                with raw_path.open("xb") as raw_file:
                    raw_file.write(raw)
                payload = json.loads(raw_path.read_text(encoding="utf-8"))
                if "error" in payload:
                    code = str(payload["error"].get("code", ""))
                    if code not in {"ratelimited", "maxlag", "readonly"}:
                        raise RuntimeError(f"Wikimedia API hatası: {payload['error']}")
                    raise RetryableApiError(code)
                self.success_count += 1
                time.sleep(self.delay)
                return payload
            except HTTPError as exc:
                retryable = exc.code == 429 or 500 <= exc.code <= 599
                if not retryable or attempt == RETRY_LIMIT - 1:
                    raise RuntimeError(f"Wikimedia API HTTP {exc.code} yanıtı verdi.") from exc
                retry_after = exc.headers.get("Retry-After")
                wait_seconds = _retry_delay(attempt, retry_after)
                self.retry_count += 1
                print(f"HTTP {exc.code}; {wait_seconds:.0f} sn bekleyip yeniden deniyorum.", flush=True)
                time.sleep(wait_seconds)
            except (URLError, TimeoutError, RetryableApiError, json.JSONDecodeError) as exc:
                if isinstance(exc, URLError) and isinstance(exc.reason, ssl.SSLCertVerificationError):
                    raise RuntimeError(
                        "Wikimedia TLS sertifikası güvenilir CA deposuyla doğrulanamadı; "
                        "sertifika denetimi kapatılmadı."
                    ) from exc
                if attempt == RETRY_LIMIT - 1:
                    raise RuntimeError(f"Wikimedia API isteği başarısız: {exc}") from exc
                wait_seconds = _retry_delay(attempt, None)
                self.retry_count += 1
                print(f"API/geçici ağ hatası; {wait_seconds:.0f} sn sonra tekrar deniyorum.", flush=True)
                time.sleep(wait_seconds)
        raise RuntimeError("Wikimedia API isteği tekrar sınırını aştı.")


class RetryableApiError(Exception):
    pass


def _trusted_ssl_context() -> ssl.SSLContext:
    """Use a present system CA bundle and keep HTTPS certificate checks enabled."""
    defaults = ssl.get_default_verify_paths()
    candidates = [
        defaults.cafile,
        "/etc/ssl/cert.pem",  # macOS systems that expose the system bundle here
        "/etc/ssl/certs/ca-certificates.crt",  # common Linux path
        "/opt/homebrew/etc/openssl@3/cert.pem",  # Homebrew OpenSSL path
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return ssl.create_default_context(cafile=candidate)
    return ssl.create_default_context()


def _retry_delay(attempt: int, retry_after: str | None) -> float:
    if retry_after:
        try:
            return max(1.0, min(float(retry_after), 120.0))
        except ValueError:
            pass
    return min(2.0**attempt, 60.0)


def _source_links(page: dict[str, Any]) -> tuple[str, str]:
    title = str(page.get("title", ""))
    revision = page.get("lastrevid")
    query = urlencode({"title": title, "oldid": revision})
    revision_url = f"https://tr.wikipedia.org/w/index.php?{query}"
    history_query = urlencode({"title": title, "action": "history"})
    history_url = f"https://tr.wikipedia.org/w/index.php?{history_query}"
    return revision_url, history_url


def write_sources_report(
    path: Path,
    *,
    articles: list[dict[str, Any]],
    paragraph_count: int,
    text: str,
    api: WikimediaApi,
    target_mb: float,
    raw_dir: Path,
    access_date: str,
) -> None:
    byte_size = len(text.encode("utf-8"))
    unique_chars = len(set(text))
    lines = [
        "# Alaz-1M v1 veri kaynağı ve atıf",
        "",
        "## Kaynak ve erişim",
        "",
        "- Kaynak: [Türkçe Vikipedi](https://tr.wikipedia.org/), yalnızca ana ad alanındaki maddeler.",
        f"- API: [MediaWiki Action API]({API_URL}); maddelerin güncel wikitext revizyonları (`prop=revisions`, `rvprop=content`).",
        f"- API erişim tarihi: {access_date} (UTC). Dump kullanılmadı; seri API erişimi yapıldı.",
        f"- İstekler: {api.request_count} toplam ({api.success_count} başarılı, {api.retry_count} yeniden deneme); başarılı istekler arasında {api.delay:g} sn bekleme.",
        f"- Ham yanıt dizini: `{raw_dir}` (depo dışında).",
        "",
        "## Lisans ve atıf",
        "",
        "Türkçe Vikipedi maddelerindeki metin, kaynak sayfadaki lisans notları saklı kalmak üzere CC BY-SA 4.0 koşullarına göre yeniden kullanılmıştır. Wikimedia'nın [kullanım koşulları](https://foundation.wikimedia.org/wiki/Terms_of_Use) ve [CC BY-SA 4.0 lisans metni](https://creativecommons.org/licenses/by-sa/4.0/) açıklamalarını inceleyin.",
        "",
        "Bu dosya paragraf seçme, temizleme, tekrar ayıklama ve karakter filtresi uygulanarak değiştirilmiştir. Her kaynak maddesinin sabit revizyon bağlantısı ve katkıcı geçmişi aşağıda verilmiştir. Bu veriden eğitilmiş ağırlıkların paylaşılması halinde lisans koşullarını kontrol edin; atıf ve aynı lisansla paylaşım yükümlülükleri için hukuki değerlendirme yapın.",
        "",
        "## Uygulanan filtreler",
        "",
        "- API'den güncel madde revizyonlarının wikitext gövdesi alındı; wikitext/HTML işaretlemesi, şablonlar, kategoriler, tablolar, referanslar ve bağlantı işaretlemesi ayıklandı.",
        "- Yönlendirmeler API sorgusunda dışlandı; anlam ayrımı ve silinmeye aday maddeler elendi.",
        "- Kaynakça, notlar, dipnotlar, ayrıca bakınız, dış bağlantılar ve ileri okuma bölümleri alınmadı.",
        f"- {PARAGRAPH_MIN_CHARS} karakterden kısa paragraflar, liste satırları, tekrarlanan paragraflar ve {len(ALLOWED_CHARS)} karakterlik izinli Latin/Türkçe karakter kümesi dışındaki karakter içeren paragraflar elendi.",
        "- Paragraflar arasında boş satır kullanıldı; Unicode normalizasyonu uygulanmadı.",
        "",
        "## Veri özeti",
        "",
        f"- Dahil edilen madde: {len(articles)}",
        f"- Dahil edilen paragraf: {paragraph_count}",
        f"- UTF-8 boyutu: {byte_size:,} bayt ({byte_size / 1_000_000:.3f} MB, hedef {target_mb:g} MB)",
        f"- Unicode karakter sayısı: {len(text):,}",
        f"- Benzersiz karakter sayısı: {unique_chars}",
        "",
        "## Dahil edilen maddeler ve revizyonlar",
        "",
        "Her sabit revizyon bağlantısı o anki kaynak metne; geçmiş bağlantısı madde katkıcılarına gider.",
        "",
    ]
    for page in articles:
        revision_url, history_url = _source_links(page)
        title = str(page.get("title", "")).replace("[", "\\[").replace("]", "\\]")
        lines.append(
            f"- [{title} — revizyon {page.get('lastrevid', 'bilinmiyor')}]({revision_url}) "
            f"— [katkıcı geçmişi]({history_url})"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def prepare_corpus(
    *,
    output_path: Path,
    raw_dir: Path,
    target_mb: float,
    delay: float,
    max_requests: int,
    repo_root: Path,
    force: bool = False,
) -> dict[str, Any]:
    if not MIN_TARGET_MB <= target_mb <= MAX_TARGET_MB:
        raise ValueError("--target-mb 2 ile 20 arasında olmalı.")
    if delay < REQUEST_DELAY_SECONDS:
        raise ValueError("--request-delay en az 1 saniye olmalı.")
    if max_requests <= 0:
        raise ValueError("--max-requests sıfırdan büyük olmalı.")
    sources_path = output_path.parent / "DATA_SOURCES.md"
    existing = [path for path in (output_path, sources_path) if path.exists()]
    if existing and not force:
        paths = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"Çıktı zaten var: {paths}. Üzerine yazmak için --force kullanın.")
    raw_dir = raw_dir.resolve()
    try:
        raw_dir.relative_to(repo_root.resolve())
    except ValueError:
        pass
    else:
        raise ValueError("Ham veri dizini depo dışında olmalı (ör. /tmp/alaz-trwiki-raw-1).")
    if not raw_dir.is_dir() or any(raw_dir.iterdir()):
        raise ValueError("Ham veri dizini yeni ve boş olmalı.")
    api = WikimediaApi(raw_dir, delay=delay)
    target_bytes = int(target_mb * 1_000_000)
    accepted_paragraphs: list[str] = []
    seen_paragraphs: set[str] = set()
    seen_page_ids: set[int] = set()
    included_pages: list[dict[str, Any]] = []
    paragraph_count = 0
    current_bytes = 0
    continuation: dict[str, Any] = {}
    reached_target = False

    while api.request_count < max_requests and not reached_target:
        params: dict[str, Any] = {
            "action": "query",
            "format": "json",
            "formatversion": 2,
            "generator": "random",
            "grnnamespace": 0,
            "grnfilterredir": "nonredirects",
            "grnminsize": 1000,
            "grnlimit": PAGE_BATCH_SIZE,
            "prop": "info|revisions|pageprops|categories",
            "inprop": "url",
            "rvprop": "content",
            "rvslots": "main",
            "cllimit": "max",
            "maxlag": 5,
        }
        params.update(continuation)
        payload = api.get_json(params)
        pages = payload.get("query", {}).get("pages", [])
        for page in pages:
            page_id = page.get("pageid")
            if not isinstance(page_id, int) or page_id in seen_page_ids or is_rejected_page(page):
                continue
            seen_page_ids.add(page_id)
            paragraphs = clean_article_text(page_wikitext(page))
            accepted_from_page = 0
            for paragraph in paragraphs:
                if paragraph in seen_paragraphs:
                    continue
                separator = 2 if accepted_paragraphs else 0
                proposed_bytes = len(paragraph.encode("utf-8")) + separator
                if current_bytes + proposed_bytes + 1 > target_bytes:
                    if current_bytes >= target_bytes * 0.98:
                        reached_target = True
                        break
                    continue
                accepted_paragraphs.append(paragraph)
                seen_paragraphs.add(paragraph)
                accepted_from_page += 1
                paragraph_count += 1
                current_bytes += proposed_bytes
                if current_bytes >= target_bytes:
                    reached_target = True
                    break
            if accepted_from_page:
                included_pages.append(page)
            if reached_target:
                break

        continuation = payload.get("continue", {})
        if continuation and not pages:
            continuation = {}
        if api.success_count % 5 == 0:
            print(
                f"İstek {api.request_count}: {current_bytes / 1_000_000:.2f} MB, "
                f"{len(included_pages)} madde, {paragraph_count} paragraf.",
                flush=True,
            )

    text = "\n\n".join(accepted_paragraphs).strip() + "\n"
    byte_size = len(text.encode("utf-8"))
    if byte_size < MIN_TARGET_MB * 1_000_000:
        raise RuntimeError(
            f"Yalnızca {byte_size / 1_000_000:.2f} MB temiz metin toplandı; "
            "en az 2 MB hedefleniyor. Ham API yanıtları korundu; daha sonra yeniden deneyin."
        )
    if byte_size > MAX_TARGET_MB * 1_000_000:
        raise RuntimeError("Temiz metin 20 MB üst sınırını aştı; çıktı yazılmadı.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8", newline="\n")
    access_date = datetime.now(timezone.utc).date().isoformat()
    report_path = output_path.parent / "DATA_SOURCES.md"
    write_sources_report(
        report_path,
        articles=included_pages,
        paragraph_count=paragraph_count,
        text=text,
        api=api,
        target_mb=target_mb,
        raw_dir=raw_dir,
        access_date=access_date,
    )
    summary = {
        "out": str(output_path),
        "sources_report": str(report_path),
        "raw_dir": str(raw_dir),
        "api_requests": api.request_count,
        "successful_requests": api.success_count,
        "retries": api.retry_count,
        "articles": len(included_pages),
        "paragraphs": paragraph_count,
        "bytes": byte_size,
        "megabytes": byte_size / 1_000_000,
        "characters": len(text),
        "unique_characters": len(set(text)),
        "target_reached": reached_target,
        "access_date_utc": access_date,
    }
    return summary


HAND_DIALOGUES = [
    ("Merhaba", "Merhaba! Ben Alaz. Sana nasıl yardımcı olabilirim?"),
    ("Selam", "Selam! Bir konu hakkında kısa bilgi isteyebilirsin."),
    ("Günaydın", "Günaydın! Bugün ne öğrenmek istersin?"),
    ("İyi akşamlar", "İyi akşamlar! Sana nasıl yardımcı olabilirim?"),
    ("Nasılsın?", "Ben bir dil modeliyim, duygularım yok. Sohbet etmeye hazırım."),
    ("Sen kimsin?", "Ben Alaz, Vikipedi metinleriyle eğitilmiş küçük bir Türkçe karakter modeliyim. Yanıtlarım yanlış olabilir."),
    ("Adın ne?", "Adım Alaz. Küçük bir Türkçe karakter dil modeliyim."),
    ("Ne yapabilirsin?", "Türkçe metin üretebilir ve kısa sorulara yanıt vermeyi deneyebilirim."),
    ("Bana yardım eder misin?", "Elbette, sorunu yaz. Elimden geldiğince kısa bir yanıt üretebilirim."),
    ("Teşekkür ederim", "Rica ederim! Başka bir sorun varsa yazabilirsin."),
    ("Sağ ol", "Rica ederim, yardımcı olabildiysem ne güzel."),
    ("Görüşürüz", "Görüşürüz! İyi günler."),
    ("Hoşça kal", "Hoşça kal! Yeniden görüşmek üzere."),
    ("İyi geceler", "İyi geceler!"),
    ("Türkçe biliyor musun?", "Türkçe metinlerle eğitildim ve Türkçe yanıt üretmeyi deneyebilirim."),
    ("Bir insan mısın?", "Hayır, ben Alaz adlı küçük bir dil modeliyim."),
    ("Bilgilerin doğru mu?", "Doğruluk garantim yok. Önemli bilgileri güvenilir kaynaklardan kontrol etmelisin."),
    ("Hata yapar mısın?", "Evet, anlamsız veya yanlış bilgiler üretebilirim."),
    ("Nasıl eğitildin?", "Vikipedi metinleri ve bu metinlerden türetilen kısa diyaloglarla sıfırdan eğitildim."),
    ("Kaynağın nedir?", "Eğitim metinlerimin ana kaynağı Türkçe Vikipedi'dir."),
    ("Bugün hava nasıl?", "Güncel hava bilgisine erişimim yok."),
    ("İnternete bağlı mısın?", "Hayır, bu sohbet sırasında internetten bilgi almıyorum."),
    ("Beni anlıyor musun?", "Karakter dizilerinden metin üretirim. İnsan gibi anlama garantim yok."),
    ("Bir konu öner", "Tarih, coğrafya veya bilim hakkında kısa bir soru sorabilirsin."),
    ("Kısa cevap verir misin?", "Elbette, kısa bir yanıt üretmeyi deneyebilirim."),
    ("Bilmiyorsan ne dersin?", "Bilmiyorum. Bu bilgiyi güvenilir bir kaynaktan kontrol etmelisin."),
    ("Sohbet edelim", "Olur! Ne hakkında konuşmak istersin?"),
    ("Yardım", "Bir kavram için nedir, bir kişi için kimdir diye sorabilirsin."),
    ("Özür dilerim", "Sorun değil. Sohbete devam edebiliriz."),
    ("Memnun oldum", "Ben de sohbet etmeye hazırım. Ne öğrenmek istersin?"),
]


def dialogue(question: str, answer: str) -> str:
    return f"Kullanıcı: {question}\nAlaz: {answer}\n\n"


def article_qa(page: dict[str, Any], paragraphs: list[str]) -> list[str]:
    """İlk 1–2 cümleyi yanıt olarak kullanır; kişilerde kimdir kalıbını ekler."""
    title = str(page.get("title", "")).strip()
    if not title or not paragraphs or not set(title) <= ALLOWED_CHARS:
        return []
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-ZÇĞİÖŞÜ])", paragraphs[0])
    answer = " ".join(sentences[:2]).strip()
    questions = [f"{title} nedir?", f"{title} hakkında bilgi verir misin?"]
    categories = " ".join(str(item.get("title", "")) for item in page.get("categories", []))
    if re.search(r"doğumlular|ölümler", categories, re.I) or re.search(r"\(d\.|\bdoğumlu\b", answer):
        questions.insert(0, f"{title} kimdir?")
    return [dialogue(question, answer) for question in questions]


def mix_dialogues(prose: list[str], qa: list[str], ratio: float = 0.28) -> tuple[str, dict[str, Any]]:
    """Byte oranını hedefler ve tam paragrafları/diyalogları sabit tohumla karıştırır."""
    if not 0.25 <= ratio <= 0.30:
        raise ValueError("Diyalog oranı 0.25–0.30 arasında olmalı.")
    rng = random.Random(1337)
    prose_chunks = [paragraph + "\n\n" for paragraph in prose]
    prose_bytes = sum(len(chunk.encode("utf-8")) for chunk in prose_chunks)
    target = int(prose_bytes * ratio / (1 - ratio))
    hand = [dialogue(question, answer) for question, answer in HAND_DIALOGUES]
    hand_bytes = sum(len(chunk.encode("utf-8")) for chunk in hand)
    # Kısa selamlaşmaları öğrenmesi için diyalog bütçesinin yaklaşık %15'i.
    repeats = max(1, int(target * 0.15 / hand_bytes))
    selected = hand * repeats
    used = hand_bytes * repeats
    candidates = list(dict.fromkeys(qa))
    rng.shuffle(candidates)
    for item in candidates:
        size = len(item.encode("utf-8"))
        if used + size <= target:
            selected.append(item)
            used += size
        if target - used < 100:
            break
    if used < target * 0.98:
        raise ValueError("Hedef diyalog oranı için yeterli benzersiz madde QA'sı yok.")
    chunks = prose_chunks + selected
    rng.shuffle(chunks)
    text = "".join(chunks)
    return text, {"prose_bytes": prose_bytes, "dialogue_bytes": used,
                  "dialogue_ratio": used / (used + prose_bytes),
                  "qa_dialogues": len(selected) - repeats * len(hand),
                  "hand_dialogues": len(hand), "hand_repeats": repeats}


def extend_corpus(*, output_path: Path, raw_dir: Path, target_mb: float, delay: float,
                  max_requests: int, repo_root: Path, existing_raw_dir: Path | None,
                  ratio: float = 0.28) -> dict[str, Any]:
    """V1 korpusunu korur; eski ham yanıtları QA ve tekilleştirme için yeniden kullanır."""
    if delay < 1 or max_requests <= 0 or not 0.25 <= ratio <= 0.30:
        raise ValueError("En az 1 sn ara, pozitif istek sınırı ve %25–30 diyalog oranı gerekir.")
    if not MIN_TARGET_MB <= target_mb <= MAX_TARGET_MB:
        raise ValueError("Hedef 2–20 MB arasında olmalı.")
    raw_dir = raw_dir.resolve()
    try:
        raw_dir.relative_to(repo_root.resolve())
    except ValueError:
        pass
    else:
        raise ValueError("Ham veri dizini depo dışında olmalı.")
    if not raw_dir.is_dir() or any(raw_dir.iterdir()):
        raise ValueError("Yeni ham veri dizini boş olmalı.")
    source_path = output_path.parent / "DATA_SOURCES.md"
    old_sources = source_path.read_text(encoding="utf-8")
    old_text = output_path.read_text(encoding="utf-8")
    if "Kullanıcı:" in old_text:
        raise ValueError("--append yalnızca düzyazı v1 korpusuna uygulanabilir; karışımı yeniden eklemeyin.")
    prose = list(dict.fromkeys(paragraph.strip() for paragraph in old_text.split("\n\n") if paragraph.strip()))
    if not set(old_text) <= ALLOWED_CHARS:
        raise ValueError("Eski korpusta izin listesi dışındaki karakterler var.")
    seen_paragraphs = set(prose)
    existing_titles = {unquote_plus(title) for title in re.findall(r"\?title=([^&\s)]+)&oldid=", old_sources)}
    if existing_raw_dir is None:
        match = re.search(r"Ham yanıt dizini: `([^`]+)`", old_sources)
        if match:
            existing_raw_dir = Path(match.group(1))
    if existing_raw_dir is None or not existing_raw_dir.is_dir():
        raise ValueError("Eski maddelerin QA'sı için --existing-raw-dir ile önceki ham yanıtları verin.")
    seen_ids: set[int] = set()
    qa: list[str] = []
    recovered: set[str] = set()
    for raw_path in sorted(existing_raw_dir.glob("*.raw.json")):
        payload = json.loads(raw_path.read_text(encoding="utf-8"))
        for page in payload.get("query", {}).get("pages", []):
            if isinstance(page.get("pageid"), int):
                seen_ids.add(page["pageid"])
            title = str(page.get("title", ""))
            if title in existing_titles and title not in recovered:
                paragraphs = [p for p in clean_article_text(page_wikitext(page)) if p in seen_paragraphs]
                qa.extend(article_qa(page, paragraphs))
                recovered.add(title)
    if not existing_titles <= recovered:
        raise ValueError("Eski kaynak raporundaki bazı maddeler ham yanıtlarda bulunamadı.")
    api = WikimediaApi(raw_dir, delay)
    prose_bytes = sum(len((p + "\n\n").encode("utf-8")) for p in prose)
    target_prose = int(target_mb * 1_000_000 * (1 - ratio))
    added_pages: list[dict[str, Any]] = []
    continuation: dict[str, Any] = {}
    # Örnek sohbet sorularının maddelerini de yeni metin olarak kapsa.
    special = True
    while api.request_count < max_requests and prose_bytes < target_prose * 0.999:
        params = {"action": "query", "format": "json", "formatversion": 2,
                  "prop": "info|revisions|pageprops|categories", "inprop": "url",
                  "rvprop": "content", "rvslots": "main", "cllimit": "max", "maxlag": 5}
        if special:
            params["titles"] = "İstanbul|Mustafa Kemal Atatürk"
            special = False
        else:
            params.update(generator="random", grnnamespace=0, grnfilterredir="nonredirects",
                          grnminsize=1000, grnlimit=PAGE_BATCH_SIZE)
            params.update(continuation)
        payload = api.get_json(params)
        for page in payload.get("query", {}).get("pages", []):
            page_id, title = page.get("pageid"), str(page.get("title", ""))
            if not isinstance(page_id, int) or page_id in seen_ids or title in existing_titles or is_rejected_page(page):
                continue
            seen_ids.add(page_id)
            existing_titles.add(title)
            paragraphs = clean_article_text(page_wikitext(page))
            accepted = []
            for paragraph in paragraphs:
                size = len((paragraph + "\n\n").encode("utf-8"))
                if paragraph in seen_paragraphs or prose_bytes + size > target_prose:
                    continue
                prose.append(paragraph)
                seen_paragraphs.add(paragraph)
                accepted.append(paragraph)
                prose_bytes += size
            if accepted:
                qa.extend(article_qa(page, accepted))
                added_pages.append({key: page[key] for key in ("title", "pageid", "lastrevid") if key in page})
        continuation = payload.get("continue", {})
        if api.success_count % 25 == 0:
            print(f"İstek {api.request_count}: düzyazı {prose_bytes / 1e6:.2f} MB, yeni madde {len(added_pages)}", flush=True)
    if prose_bytes < target_prose * 0.98:
        raise RuntimeError("İstek sınırında hedefe ulaşılamadı; eski korpus değiştirilmedi, ham veri korundu.")
    text, stats = mix_dialogues(prose, qa, ratio)
    if len(set(text)) > 150:
        raise ValueError("Sözlük 150 karakter sınırını aştı.")
    output_path.write_text(text, encoding="utf-8", newline="\n")
    summary = stats | {"bytes": len(text.encode("utf-8")), "unique_characters": len(set(text)),
                       "existing_articles": len(recovered), "new_articles": len(added_pages),
                       "api_requests": api.request_count, "raw_dir": str(raw_dir),
                       "existing_raw_dir": str(existing_raw_dir)}
    lines = ["# Alaz-10M v2 veri kaynağı ve atıf", "",
             f"Erişim: {datetime.now(timezone.utc).date().isoformat()}. Eski 4,89 MB korpus yeniden indirilmeden korundu.",
             "Türkçe Vikipedi düzyazısı ve ilk 1–2 cümleden türetilmiş sentetik QA: **CC BY-SA 4.0**. Atıflar ve katkıcı geçmişleri aşağıdadır.",
             "QA soru kalıpları proje tarafından yazıldı; yanıtlar kaynak maddelerin temizlenmiş giriş cümleleridir. 30 elle yazılmış selamlaşma/yardım diyaloğu da CC BY-SA 4.0 ile sunulur.",
             "Tam paragraflar ve diyaloglar sabit tohumla karıştırıldı. Madde kimliği/başlığı ve aynı paragraflar tekilleştirildi. Selamlaşmalar öğrenme için tekrarlandı.",
             f"API: seri, {delay:g} sn ara, User-Agent `{USER_AGENT}`. Ham veri depo dışında `{raw_dir}`.",
             "", "## V2 özeti", ""]
    lines += [f"- {key}: {value}" for key, value in summary.items()]
    lines += ["", "## Yeni maddeler ve revizyonlar", ""]
    for page in added_pages:
        revision_url, history_url = _source_links(page)
        title = str(page["title"]).replace("[", "\\[").replace("]", "\\]")
        lines.append(f"- [{title} — revizyon {page.get('lastrevid')}]({revision_url}) — [katkıcı geçmişi]({history_url})")
    lines += ["", "## Korunan v1 atıf kaydı", "", old_sources]
    source_path.write_text("\n".join(lines), encoding="utf-8")
    (raw_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Türkçe Vikipedi'nin açık lisanslı madde metinlerinden korpus hazırla."
    )
    parser.add_argument("--out", default="data.txt", help="UTF-8 korpus çıktı yolu (varsayılan: data.txt)")
    parser.add_argument("--target-mb", type=float, default=DEFAULT_TARGET_MB, help="hedef çıktı boyutu; 2–20 MB")
    parser.add_argument("--raw-dir", default=None, help="ham API yanıtları için yeni, boş ve repo dışı dizin")
    parser.add_argument("--request-delay", type=float, default=REQUEST_DELAY_SECONDS, help="başarılı API istekleri arasındaki saniye")
    parser.add_argument("--max-requests", type=int, default=200, help="koruma için API çağrısı üst sınırı")
    parser.add_argument("--force", action="store_true", help="var olan data.txt/kaynak raporunun üzerine yaz")
    parser.add_argument("--append", action="store_true", help="mevcut v1 düzyazısını genişlet ve diyaloglarla karıştır")
    parser.add_argument("--existing-raw-dir", type=Path, help="QA için eski ham API yanıt dizini")
    parser.add_argument("--dialogue-ratio", type=float, default=0.28)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]
    try:
        if not MIN_TARGET_MB <= args.target_mb <= MAX_TARGET_MB:
            raise ValueError("--target-mb 2 ile 20 arasında olmalı.")
        raw_dir = create_raw_directory(args.raw_dir, repo_root)
        if args.append:
            summary = extend_corpus(output_path=Path(args.out).expanduser().resolve(), raw_dir=raw_dir,
                                    target_mb=args.target_mb, delay=args.request_delay,
                                    max_requests=args.max_requests, repo_root=repo_root,
                                    existing_raw_dir=args.existing_raw_dir, ratio=args.dialogue_ratio)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0
        summary = prepare_corpus(
            output_path=Path(args.out).expanduser().resolve(),
            raw_dir=raw_dir,
            target_mb=args.target_mb,
            delay=args.request_delay,
            max_requests=args.max_requests,
            repo_root=repo_root,
            force=args.force,
        )
    except (FileExistsError, OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    print("\nVeri hazırlama tamamlandı:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
