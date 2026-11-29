from pathlib import Path

from peft_rag.sections import fetch_html, is_usable, parse_sections, usability_issues

# Hand-written page. Heading markup copied from a real arXiv/LaTeXML page (LoRA, 2106.09685);
# the body markup (paragraphs, math, tables, footer) follows LaTeXML conventions but is simplified.
PAGE = """<html><body>
<header class="ltx_page_header"><nav>Menu text</nav></header>
<article class="ltx_document">
<h1 class="ltx_title ltx_title_document">LoRA: Low-Rank Adaptation of Large Language Models</h1>
<div class="ltx_abstract"><h6 class="ltx_title ltx_title_abstract">Abstract</h6>
<p class="ltx_p">We propose LoRA.</p></div>
<section class="ltx_section">
<h2 class="ltx_title ltx_title_section"><span class="ltx_tag ltx_tag_section">1 </span>Introduction</h2>
<div class="ltx_para"><p class="ltx_p">Many apps rely on <em>adaptation</em>. Rank <math alttext="r" display="inline">
<semantics><mi>r</mi><annotation encoding="application/x-tex">r</annotation></semantics></math> matters.</p></div>
<h4 class="ltx_title ltx_title_paragraph">Terminologies and Conventions</h4>
<div class="ltx_para"><p class="ltx_p">We use Transformer terms.</p></div>
</section>
<section class="ltx_section">
<h2 class="ltx_title ltx_title_section"><span class="ltx_tag ltx_tag_section">2 </span>Problem Statement</h2>
<p class="ltx_p">Some text.</p>
<h3 class="ltx_title ltx_title_subsection"><span class="ltx_tag ltx_tag_subsection">2.1 </span>Details</h3>
<table class="ltx_tabular"><tr><td>Method</td><td>Score</td></tr><tr><td>LoRA</td><td>91.2</td></tr></table>
</section>
<section class="ltx_section">
<h2 class="ltx_title ltx_title_section"><span class="ltx_tag ltx_tag_section">3 </span>Choosing
the Optimal Rank <math alttext="r"><mi>r</mi></math>?</h2>
<p class="ltx_p">Third section.</p>
</section>
<section class="ltx_section">
<h2 class="ltx_title ltx_title_section">Limitations</h2>
<p class="ltx_p">Small corpus.</p>
</section>
<section class="ltx_bibliography">
<h2 class="ltx_title ltx_title_bibliography">References</h2>
<ul class="ltx_biblist"><li class="ltx_bibitem">Houlsby et al. Adapters.</li></ul>
</section>
<section class="ltx_appendix">
<h2 class="ltx_title ltx_title_appendix"><span class="ltx_tag ltx_tag_appendix">Appendix A </span>Dataset Details</h2>
<p class="ltx_p">Appendix text.</p>
<h3 class="ltx_title ltx_title_subsection"><span class="ltx_tag ltx_tag_subsection">A.1 </span>Hyperparameters</h3>
<p class="ltx_p">Learning rate.</p>
</section>
</article>
<footer>Report issue</footer>
</body></html>"""

STUB = "<html><body><nav>Home</nav><p>Page not available.</p></body></html>"


def test_labels_and_titles():
    parsed = parse_sections(PAGE)
    assert parsed["title"] == "LoRA: Low-Rank Adaptation of Large Language Models"
    labels = [s["label"] for s in parsed["sections"]]
    assert labels == ["abstract", "1", "2", "2.1", "3", "limitations", "A", "A.1"]
    by_label = {s["label"]: s for s in parsed["sections"]}
    assert by_label["3"]["title"] == "Choosing the Optimal Rank r?"
    assert by_label["A"]["title"] == "Dataset Details"


def test_text_extraction():
    by_label = {s["label"]: s for s in parse_sections(PAGE)["sections"]}
    intro = by_label["1"]["text"]
    assert "Rank r matters." in intro
    assert "Terminologies and Conventions." in intro  # paragraph heading kept inline
    assert "We use Transformer terms." in intro
    assert "Method | Score |" in by_label["2.1"]["text"]


def test_noise_is_dropped():
    all_text = " ".join(s["text"] for s in parse_sections(PAGE)["sections"])
    assert "Houlsby" not in all_text      # references
    assert "Menu text" not in all_text    # navigation
    assert "Report issue" not in all_text  # footer
    assert "application/x-tex" not in all_text


def test_usability_check():
    assert is_usable(parse_sections(PAGE), min_sections=3, min_chars=10)
    assert not is_usable(parse_sections(PAGE))  # too short for the default threshold
    assert not is_usable(parse_sections(STUB))


def test_fetch_uses_cache_without_network(tmp_path: Path):
    (tmp_path / "1111.11111.html").write_text("<html>cached</html>", encoding="utf-8")
    (tmp_path / "2222.22222.404").touch()
    assert fetch_html("1111.11111", tmp_path) == "<html>cached</html>"
    assert fetch_html("2222.22222", tmp_path) is None


def test_usability_issues_are_explained():
    assert usability_issues(parse_sections(STUB)) == ["no_title", "few_sections(0)", "short_text(0)"]
    assert usability_issues(parse_sections(PAGE), min_sections=3, min_chars=10) == []


def test_heading_kinds_are_counted():
    kinds = parse_sections(PAGE)["heading_kinds"]
    assert kinds["section"] == 4  # 1, 2, 3 and the unnumbered Limitations
    assert kinds["subsection"] == 2
    assert kinds["paragraph"] == 1
    assert kinds["bibliography"] == 1
