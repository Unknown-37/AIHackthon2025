import re
from typing import Tuple

EMAIL_RE = re.compile(r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+')
PHONE_RE = re.compile(r'(?<!\d)(?:\+?\d{1,3}[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}(?!\d)')
SSN_RE = re.compile(r'(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)')
CARD_RE = re.compile(r'(?<!\d)(?:\d[ -]*?){13,19}(?!\d)')

def luhn_ok(s: str) -> bool:
    digits = [int(c) for c in re.sub(r'\D', '', s)]
    if len(digits) < 13 or len(digits) > 19:
        return False
    checksum = 0
    parity = (len(digits) - 2) % 2
    for i, d in enumerate(digits[:-1]):
        if i % 2 == parity:
            d = d * 2
            if d > 9: d -= 9
        checksum += d
    return (checksum + digits[-1]) % 10 == 0

def redact(text: str) -> Tuple[str, bool]:
    redacted = text
    applied = False
    for pattern in [EMAIL_RE, PHONE_RE, SSN_RE]:
        if pattern.search(redacted):
            applied = True
            redacted = pattern.sub('[REDACTED]', redacted)
    def card_sub(m):
        s = m.group(0)
        return '[REDACTED]' if luhn_ok(s) else s
    new = CARD_RE.sub(card_sub, redacted)
    if new != redacted:
        applied = True
        redacted = new
    return redacted, applied
