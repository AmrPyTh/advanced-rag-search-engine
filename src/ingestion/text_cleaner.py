import re
import unicodedata


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFC", text)

def normalize_whitespace(text: str) -> str:

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    text = re.sub(r"[^\S\n]+", " ", text)

    text = re.sub(r" *\n *", "\n", text)

    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()

def fix_hyphenated_lines(text: str) -> str:

    text = re.sub(
        r"(?<=\w)-\n(?=\w)",
        "-",
        text
    )

    return text

def merge_broken_lines(text: str) -> str:

    lines = text.split("\n")
    cleaned_lines = []

    for i, line in enumerate(lines):

        line = line.strip()

        if not line:
            cleaned_lines.append("\n")
            continue

        # Detect numbered section heading
        if (
            line.isdigit()
            and i + 1 < len(lines)
            and lines[i + 1].strip()
            and len(lines[i + 1].strip()) < 80
        ):
            cleaned_lines.append("\n\n")
            cleaned_lines.append(
                f"{line} {lines[i + 1].strip()}"
            )
            cleaned_lines.append("\n\n")
            continue

        # Skip heading title already processed
        if i > 0 and lines[i - 1].strip().isdigit():
            continue

        cleaned_lines.append(line + " ")

    return "".join(cleaned_lines).strip()

def clean_text(text: str) -> str:

    if not isinstance(text, str):
        raise TypeError("Input text must be a string")

    if not text.strip():
        return ""

    text = normalize_unicode(text)

    text = normalize_whitespace(text)

    text = fix_hyphenated_lines(text)

    text = merge_broken_lines(text)

    return text