"""Remove personal data (names, emails, phone numbers) from review text.

Runs before anything is stored or sent to the AI model, so raw personal data
never leaves this module.

Approach: regular expressions plus a second-pass check.
- Emails and phone numbers have predictable shapes, so regex catches them well.
- Names don't. Regex only catches names in predictable spots: the reviewer's own
  name (we know it from the record), "my name is X", "Mr./Ms./Dr. X", and
  sign-offs like "- John D." or "Thanks, Sarah". A name in free text
  ("Sarah at the front desk was great") is missed. In production you'd add a
  named-entity recognizer such as Microsoft Presidio or spaCy.
"""

import re
from dataclasses import dataclass, field

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

# Formats like 555-123-4567, (555) 123-4567, 555.123.4567, +1 555 123 4567.
# Requires the 3-3-4 digit pattern so ratings, prices and years don't match.
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)"
)

# One capitalised word, optionally followed by a second word or an initial ("John D.").
_NAME = r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+|\s+[A-Z]\.?)?"

# Each pattern keeps its lead-in text in the "lead" group and swaps only the name.
# (?i:...) makes only the lead-in case-insensitive; the name must stay capitalised,
# so "my name is not important" is left alone.
NAME_PATTERNS = [
    # "Mr. Smith", "Dr Jane Doe"
    re.compile(rf"(?P<lead>\b(?:Mr|Mrs|Ms|Miss|Dr)\.?\s+){_NAME}"),
    # "my name is Jane", "name's Jane"
    re.compile(rf"(?P<lead>\b(?i:my name is|name's)\s+){_NAME}"),
    # Sign-offs: "Thanks, Sarah" / "Regards, Tom B." / "Cheers, Ana"
    re.compile(rf"(?P<lead>\b(?i:thanks|thank you|regards|cheers|best),\s+){_NAME}"),
    # Trailing signature: "... great kettle. - John D."
    re.compile(rf"(?P<lead>(?:^|\s)[-–—]\s*){_NAME}\s*$"),
]


@dataclass
class MaskResult:
    text: str
    counts: dict = field(default_factory=lambda: {"name": 0, "email": 0, "phone": 0})


def _sub(pattern: re.Pattern, token: str, text: str, counts: dict, key: str) -> str:
    text, n = pattern.subn(token, text)
    counts[key] += n
    return text


def mask_text(text: str, known_names: list[str] | None = None) -> MaskResult:
    """Return the text with personal data replaced by [NAME], [EMAIL] and [PHONE]."""
    result = MaskResult(text=text)
    counts = result.counts

    # Emails first, so the "@domain" part can't be half-matched as anything else.
    text = _sub(EMAIL_RE, "[EMAIL]", text, counts, "email")
    text = _sub(PHONE_RE, "[PHONE]", text, counts, "phone")

    # Names we already know (the reviewer's name from the record). Each part of
    # the name is masked on its own, so "Jane" and "Doe" are both caught.
    # The first letter must be a capital: a reviewer called "Will" or "Hope"
    # shouldn't turn "I will buy again" into "I [NAME] buy again". The rest of
    # the name ignores case, so "JANE" still matches and a name typed as
    # "jane okafor" in the record still finds "Jane" in the text.
    for full_name in known_names or []:
        for part in full_name.split():
            if len(part) < 2:
                continue
            first, rest = re.escape(part[0].upper()), re.escape(part[1:])
            part_re = re.compile(rf"\b{first}(?i:{rest})\b")
            text = _sub(part_re, "[NAME]", text, counts, "name")

    for pattern in NAME_PATTERNS:
        text = _sub(pattern, r"\g<lead>[NAME]", text, counts, "name")

    # "[NAME] [NAME]" -> "[NAME]" so first + last name read as one person.
    text = re.sub(r"\[NAME\](?:\s+\[NAME\])+", "[NAME]", text)

    result.text = text
    return result


def find_leftover_pii(text: str) -> list[str]:
    """Second-pass check: anything that still looks like an email or phone number.

    Called right before text goes to the AI model. If this returns anything,
    the caller refuses to send the text.
    """
    return EMAIL_RE.findall(text) + PHONE_RE.findall(text)
