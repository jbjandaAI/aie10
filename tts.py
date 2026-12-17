"""Generate an MP3 from an HTML or plain-text file using Microsoft Edge's neural voices.

Usage:
    uv run --with edge-tts python tts.py streamlit_deployment_options.html
    uv run --with edge-tts python tts.py input.txt --voice en-US-AriaNeural --out out.mp3

List available voices:
    uv run --with edge-tts edge-tts --list-voices
"""

import argparse
import asyncio
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

import edge_tts


class TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "head"}:
            self.skip += 1
        elif tag in {"p", "h1", "h2", "h3", "h4", "li", "br"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style", "head"} and self.skip:
            self.skip -= 1
        elif tag in {"p", "h1", "h2", "h3", "h4", "li"}:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def extract_text(path: Path) -> str:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".html", ".htm"}:
        parser = TextExtractor()
        parser.feed(raw)
        text = "".join(parser.parts)
    else:
        text = raw
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n\n", text)
    return text.strip()


async def synthesize(text: str, voice: str, out_path: Path) -> None:
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(str(out_path))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path, help="HTML or text file to read aloud")
    ap.add_argument("--voice", default="en-US-AriaNeural",
                    help="Edge neural voice (e.g. en-US-AriaNeural, en-US-GuyNeural, en-GB-RyanNeural)")
    ap.add_argument("--out", type=Path, default=None, help="Output MP3 path")
    args = ap.parse_args()

    if not args.input.exists():
        sys.exit(f"Input file not found: {args.input}")

    text = extract_text(args.input)
    if not text:
        sys.exit("No text extracted from input.")

    out = args.out or args.input.with_suffix(".mp3")
    print(f"Synthesizing {len(text)} chars with voice {args.voice} -> {out}")
    asyncio.run(synthesize(text, args.voice, out))
    print("Done.")


if __name__ == "__main__":
    main()
