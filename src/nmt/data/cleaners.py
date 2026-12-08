"""English-Vietnamese text normalization: Unicode NFC, Vietnamese tone standardization, and text hygiene."""

from __future__ import annotations

import html
import re
import unicodedata

from nmt.config.schemas import CleaningConfig

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CONTROL_CHARS_RE = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f\u200b-\u200f\ufeff]")
_WHITESPACE_RE = re.compile(r"\s+")

_PUNCTUATION_TABLE = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
        "\u2026": "...",
    }
)

# Open-syllable Vietnamese tone-mark pairs: (old_style, new_style)
# Applied only when the syllable ends after the diphthong and is NOT preceded by "q" (e.g., quả).
_VI_TONE_OLD_TO_NEW: dict[str, str] = {
    "òa": "oà",
    "óa": "oá",
    "ỏa": "oả",
    "õa": "oã",
    "ọa": "oạ",
    "òe": "oè",
    "óe": "oé",
    "ỏe": "oẻ",
    "õe": "oẽ",
    "ọe": "oẹ",
    "ùy": "uỳ",
    "úy": "uý",
    "ủy": "uỷ",
    "ũy": "uỹ",
    "ụy": "uỵ",
}
_VI_TONE_NEW_TO_OLD: dict[str, str] = {v: k for k, v in _VI_TONE_OLD_TO_NEW.items()}


def _build_tone_regex(mapping: dict[str, str]) -> re.Pattern[str]:
    alternatives = "|".join(re.escape(k) for k in mapping)
    # Word-boundary-aware match on open syllables (no trailing letter), skipping `qu-` initials
    return re.compile(rf"(?<!q)(?<!Q)({alternatives})(?=[^\w]|$)", flags=re.IGNORECASE | re.UNICODE)


_OLD_TO_NEW_RE = _build_tone_regex(_VI_TONE_OLD_TO_NEW)
_NEW_TO_OLD_RE = _build_tone_regex(_VI_TONE_NEW_TO_OLD)


def _match_case(template: str, replacement: str) -> str:
    if template.isupper():
        return replacement.upper()
    if template[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def normalize_vietnamese_tone(text: str, style: str = "new") -> str:
    """Harmonize Vietnamese diacritic placement on open oa/oe/uy syllables (`new` or `old`)."""
    mapping = _VI_TONE_OLD_TO_NEW if style == "new" else _VI_TONE_NEW_TO_OLD
    pattern = _OLD_TO_NEW_RE if style == "new" else _NEW_TO_OLD_RE

    def _replace(match: re.Match[str]) -> str:
        token = match.group(1)
        target = mapping.get(token.lower())
        if target is None:
            return token
        return _match_case(token, target)

    return pattern.sub(_replace, text)


class EnViCleaner:
    """Applies consistent Unicode, punctuation, and Vietnamese orthography normalization."""

    def __init__(self, config: CleaningConfig | None = None) -> None:
        self.config = config or CleaningConfig()

    def clean_text(self, text: str | None, is_vietnamese: bool = False) -> str:
        """Normalize a single English or Vietnamese text string."""
        if not text:
            return ""

        cleaned = str(text)
        if self.config.unescape_html:
            cleaned = html.unescape(cleaned)
        if self.config.strip_html_tags:
            cleaned = _HTML_TAG_RE.sub(" ", cleaned)

        cleaned = _CONTROL_CHARS_RE.sub("", cleaned)
        cleaned = unicodedata.normalize(self.config.unicode_form, cleaned)

        if self.config.normalize_punctuation:
            cleaned = cleaned.translate(_PUNCTUATION_TABLE)

        if is_vietnamese and self.config.normalize_vi_tone:
            cleaned = normalize_vietnamese_tone(cleaned, style=self.config.vi_tone_style)

        cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()

        if self.config.lowercase:
            cleaned = cleaned.lower()

        return cleaned

    def clean_pair(self, src_en: str | None, tgt_vi: str | None) -> tuple[str, str]:
        """Clean an (English, Vietnamese) sentence pair."""
        return (
            self.clean_text(src_en, is_vietnamese=False),
            self.clean_text(tgt_vi, is_vietnamese=True),
        )
