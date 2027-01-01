"""Turn the exact copyright report from our Rust distribution into plain text."""
from html.parser import HTMLParser
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RUST = ROOT / "tmp/prbuild/rust"


class Credits(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.in_body = self.pre = False
        self.url = ""

    def handle_starttag(self, tag, attrs):
        if tag == "body":
            self.in_body = True
        elif tag == "a":
            self.url = dict(attrs).get("href", "")
        elif tag == "pre":
            self.pre = True
            self.parts.append("\n")
        elif tag in ("h1", "h2", "h3", "li", "div", "p", "summary"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag == "pre":
            self.pre = False
        if tag == "a" and self.url.startswith("http") and self.url != self.parts[-1]:
            self.parts.append(f" <{self.url}>")
        if tag in ("h1", "h2", "h3", "li", "div", "p", "summary", "pre"):
            self.parts.append("\n")

    def handle_data(self, data):
        if self.in_body:
            self.parts.append(data if self.pre else re.sub(r"[ \t]*\n[ \t]*", "\n", data))


def main():
    version = subprocess.check_output([RUST / "bin/rustc.exe", "--version"], text=True).strip()
    doc = RUST / "share/doc/rust"
    html = (doc / "COPYRIGHT-library.html").read_text("utf8")
    parser = Credits()
    parser.feed(html)
    parser.close()
    if "Copyright notices for The Rust Standard Library" not in html or "<pre" not in html:
        raise ValueError("Unexpected copyright report")
    text = "\n".join(s.rstrip() for s in "".join(parser.parts).splitlines())
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    output = ROOT / "licenses/runtime/Rust-standard-library.txt"
    output.write_text(f"{version}\nSource: share/doc/rust/COPYRIGHT-library.html\n\n{text}\n",
                      encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
