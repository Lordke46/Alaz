import pytest

from tools.prepare_trwiki import (
    ALLOWED_CHARS,
    clean_article_text,
    create_raw_directory,
    is_rejected_page,
    page_wikitext,
    strip_wikitext,
)


def test_wikitext_cleanup_removes_markup_references_templates_tables_and_sources():
    wikitext = """'''Türkçe''' [[Türkçe|dil]] ve [https://example.org açık kaynaklar], ç, ğ, ı, İ, ö, ş, ü için kullanılan kapsamlı bir yazı örneğidir.<ref>Bu referans temizlenmeli.</ref>
{{Bilgi kutusu|iç={{alt şablon|gizli metin}}}}
{| class=\"wikitable\"
| tablo içeriği çıkarılmalı
|}
[[Kategori:Örnek]]

== Kaynakça ==
* Kaynak listesi bu bölümle birlikte atılmalı.
"""

    paragraphs = clean_article_text(wikitext)

    assert len(paragraphs) == 1
    assert "dil" in paragraphs[0]
    assert "açık kaynaklar" in paragraphs[0]
    assert all(char in paragraphs[0] for char in "çğıİöşü")
    assert "[[" not in paragraphs[0] and "]]" not in paragraphs[0]
    assert not any(token in paragraphs[0] for token in ("referans", "şablon", "tablo", "Kaynakça", "Kategori:"))


def test_cleaner_keeps_prose_and_drops_short_non_latin_and_list_paragraphs():
    prose = "Türkçe karakterlerle yazılmış bu yeterince uzun paragraf, temizlenip eğitim verisinde tutulmalıdır."
    cyrillic = "Кирil alfabesi içeren bu uzun paragraf karakter filtresi nedeniyle korpusa alınmamalıdır."
    short = "Kısa metin."
    bullet = "* Bu liste maddesi temizlenip metin olmamalıdır."
    source = "\n\n".join((prose, cyrillic, short, bullet))

    assert clean_article_text(source) == [prose]
    assert 100 <= len(ALLOWED_CHARS) <= 150
    assert set("çğıİöşüÇĞIİÖŞÜ") <= ALLOWED_CHARS


def test_cleanup_removes_references_and_raw_html():
    cleaned = strip_wikitext("Paragraf <ref name=\"x\">çıkar</ref> kalır.<br/>Yeni satır.")

    assert "çıkar" not in cleaned
    assert "<ref" not in cleaned
    assert "\n" in cleaned


def test_cleanup_drops_html_table_and_link_list_content():
    text = (
        "Bu paragraf yeterince uzundur ve normal düzyazı olarak korpusta kalmalıdır.\n\n"
        "<table><tr><td>Tablo içeriği</td></tr></table>\n\n"
        "<ul><li>Liste bağlantısı</li><li>Başka bağlantı</li></ul>"
    )

    assert clean_article_text(text) == [
        "Bu paragraf yeterince uzundur ve normal düzyazı olarak korpusta kalmalıdır."
    ]


def test_cleanup_drops_wikitext_list_items_without_space_after_marker():
    prose = "Bu yeterince uzun bir paragraftır ve metin korpusunda kalması beklenir."
    bibliography = "*Kaynak yazarı (2020). Kitap adı ve diğer bibliyografik bilgiler."

    assert clean_article_text(f"{prose}\n\n{bibliography}") == [prose]


def test_cleanup_drops_colon_indented_mediawiki_list_lines():
    prose = "Bu yeterince uzun paragraf normal Türkçe düzyazı olarak korunmalıdır."
    indented = ": Bu girintili liste satırı eğitim metninden çıkarılmalıdır."
    compact = ":*Bu kompakt liste satırı da eğitim metninden çıkarılmalıdır."

    assert clean_article_text(f"{prose}\n\n{indented}\n{compact}") == [prose]


@pytest.mark.parametrize(
    "heading",
    ["Ayrıca bakınız", "Dış bağlantılar", "Kaynakça", "Dipnotlar", "İleri okuma"],
)
def test_cleanup_stops_at_reference_and_link_sections(heading):
    lead = "Bu yeterince uzun Türkçe giriş paragrafı kaynak ve bağlantı bölümlerinden önce kalır."
    source = f"{lead}\n\n== {heading} ==\n\nBu bölümün metni atılmalıdır."

    assert clean_article_text(source) == [lead]


def test_duplicate_paragraphs_are_kept_once():
    paragraph = "Bu paragraf yeterince uzundur ve tekrarları tekilleştirmek için kullanılır."

    assert clean_article_text(f"{paragraph}\n\n{paragraph}") == [paragraph]


@pytest.mark.parametrize(
    "page",
    [
        {"title": "Örnek", "redirect": {"title": "Hedef"}},
        {"title": "Örnek (anlam ayrımı)"},
        {"title": "Örnek", "pageprops": {"disambiguation": ""}},
        {"title": "Örnek", "categories": [{"title": "Kategori:Silinmeye aday maddeler"}]},
        {
            "title": "Örnek",
            "revisions": [{"slots": {"main": {"content": "{{Silinmeye aday gösterilmiştir}}"}}}],
        },
    ],
)
def test_disambiguation_redirect_and_deletion_candidates_are_rejected(page):
    assert is_rejected_page(page)


def test_raw_directory_must_be_new_empty_and_outside_repository(tmp_path):
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    raw_path = tmp_path / "new-raw"

    created = create_raw_directory(raw_path, repo_root)

    assert created == raw_path.resolve()
    assert list(created.iterdir()) == []
    with pytest.raises(FileExistsError, match="zaten var"):
        create_raw_directory(raw_path, repo_root)
    with pytest.raises(ValueError, match="depo dışında"):
        create_raw_directory(repo_root / "raw", repo_root)


def test_page_wikitext_reads_modern_and_legacy_api_revision_shapes():
    assert page_wikitext({"revisions": [{"slots": {"main": {"content": "A"}}}]}) == "A"
    assert page_wikitext({"revisions": [{"slots": {"main": {"*": "B"}}}]}) == "B"
    assert page_wikitext({"revisions": []}) == ""
