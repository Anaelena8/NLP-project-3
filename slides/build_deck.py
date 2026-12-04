"""Builds the full deck slides_P3.html from slides_1-4bc-5.html (Pravallika) and slides_2-4a.html (Ana-Elena).
Order: 1, 2, 3, 4a, 4b+4c, 5 (6 slides). Edit the two source files, then:

    python slides/build_deck.py
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless --no-pdf-header-footer \
        --print-to-pdf=slides/slides_P3.pdf slides/slides_P3.html
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sections(name):
    html = (HERE / name).read_text(encoding="utf-8")
    return html, {m.group(1): m.group(0) for m in re.finditer(r"<!-- =+ slide (\w+) =+ -->\s*<section class=\"slide\">.*?</section>", html, flags=re.S)}


def main():
    a_html, a = sections("slides_1-4bc-5.html")
    _, b = sections("slides_2-4a.html")
    by = {**a, **b}
    order = ["1", "2", "3", "4a", "4bc", "5"]
    missing = [o for o in order if o not in by]
    assert not missing, missing
    head = a_html[: a_html.index("<body>")]
    head = head.replace("<title>Project 3 slides 1, 4b+4c, 5</title>", "<title>NLP1 Project 3: TweetEval emoji with an LLM</title>")
    head = re.sub(r"<!-- Pravallika's part.*?-->", "<!-- Full deck, built by slides/build_deck.py from slides_1-4bc-5.html and slides_2-4a.html."
                  " Edit those, not this file. -->", head, flags=re.S)
    body = "\n\n".join(by[o] for o in order)
    (HERE / "slides_P3.html").write_text(head + "<body>\n\n" + body + "\n\n</body>\n</html>\n", encoding="utf-8")
    print("slides_P3.html:", ", ".join(order))


if __name__ == "__main__":
    main()
