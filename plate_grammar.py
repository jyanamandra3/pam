
import re
from typing import Optional, Tuple, List

# -----------------------------
# Noise prefixes
# -----------------------------
# NOISE_PREFIXES = ("INC", "INO", "IN", "ON", "IND")
NOISE_PREFIXES = tuple(sorted(("INC", "INO", "IN", "ON", "IND"), key=len, reverse=True))


# -----------------------------
# Valid State Codes
# -----------------------------
VALID_STATES = {
    "TS","TG","AP","MH","KA","TN","DL","UP","GJ","RJ","HR","WB",
    "KL","MP","PB","CH","CG","OD","BR","JH","UK","HP","JK","GA"
}

# -----------------------------
# OCR Confusion Maps
# -----------------------------
DIGIT_TO_LETTER = {
    '0': ['O','Q'],
    '6': ['G'],
    '1': ['I'],
    '5': ['S'],
    '8': ['B']
}

LETTER_TO_DIGIT = {
    'O': '0',
    'Q': '0',
    'D': '0',
    'G': '6',
    'I': '1',
    'S': '5',
    'B': '8'
}

# -----------------------------
# Plate Grammars (STRICT)
# -----------------------------
PLATE_GRAMMARS = [

    # BH – YYBH1234
    {"regex": re.compile(r'\d{2}BH\d{4}'), "mask": "DDLLDDDD"},

    # BH – YYBH1234A
    {"regex": re.compile(r'\d{2}BH\d{4}[A-Z]'), "mask": "DDLLDDDDL"},

    # BH – YYBH1234AA
    {"regex": re.compile(r'\d{2}BH\d{4}[A-Z]{2}'), "mask": "DDLLDDDDLL"},

    # Delhi – DL9CAV9034
    {"regex": re.compile(r'DL\d[A-Z]{3}\d{4}'), "mask": "LLDLLLDDDD"},

    # Delhi – DL22CA1234
    {"regex": re.compile(r'DL\d{2}[A-Z]{2}\d{4}'), "mask": "LLDDLLDDDD"},

    # Standard – TS09AB1234
    {"regex": re.compile(r'[A-Z]{2}\d{2}[A-Z]{2}\d{4}'), "mask": "LLDDLLDDDD"},

    # Standard – TS22F5125
    {"regex": re.compile(r'[A-Z]{2}\d{2}[A-Z]\d{4}'), "mask": "LLDDLDDDD"},
    
    #Legacy Indian plate
    {
    "regex": re.compile(r'[A-Z]{2}\d{2}\d{4}'),
    "mask":  "LLDDDDDD"},
]

# -----------------------------
# Normalization
# -----------------------------
def normalize_text(text: str) -> str:
    text = text.upper()
    text = re.sub(r'[^A-Z0-9]', '', text)

    for p in NOISE_PREFIXES:
        # print("p in noise prefix",p)
        # print("True False",text.startswith(p))
        if text.startswith(p):
            text = text[len(p):]
            # print("text",text)
            break
    return text

# -----------------------------
# Anchor Validation
# -----------------------------
def is_valid_anchor(window: str) -> bool:
    return (
        window[:2] in VALID_STATES or
        window.startswith("BH") or
        window[2:4] == "BH"
    )

# -----------------------------
# Position-aware correction
# -----------------------------
def correct_by_mask(candidate: str, mask: str) -> str:
    out = list(candidate)
    for i, (ch, m) in enumerate(zip(candidate, mask)):
        if m == 'L' and ch.isdigit():
            out[i] = DIGIT_TO_LETTER.get(ch, [ch])[0]
        elif m == 'D' and ch.isalpha():
            out[i] = LETTER_TO_DIGIT.get(ch, ch)
    return ''.join(out)

# -----------------------------
# Strict Grammar Check
# -----------------------------
def matches_any_strict_grammar(text: str) -> bool:
    return any(g["regex"].fullmatch(text) for g in PLATE_GRAMMARS)

# -----------------------------
# District Zero Padding (NEW)
# -----------------------------
def expand_missing_district_zero(text: str) -> List[str]:
    """
    AP7A2345  -> AP07A2345
    TS9B1234  -> TS09B1234
    """
    candidates = [text]

    # Never touch BH
    if "BH" in text:
        return candidates

    m = re.fullmatch(r'([A-Z]{2})(\d)([A-Z]\d{4})', text)
    if m:
        state, digit, rest = m.groups()
        if state in VALID_STATES:
            candidates.append(state + "0" + digit + rest)

    return candidates

# -----------------------------
# Numeric Suffix Zero Padding (STATE ONLY)
# -----------------------------
def expand_missing_suffix_zero(text: str) -> List[str]:
    """
    AP39KJ9   -> AP39KJ0009
    AP39KJ99  -> AP39KJ0099
    AP39KJ999 -> AP39KJ0999
    """
    candidates = [text]

    if matches_any_strict_grammar(text):
        return candidates

    if "BH" in text:
        return candidates

    m = re.fullmatch(r'([A-Z]{2}\d{2}[A-Z]{1,2})(\d{1,3})', text)
    if m:
        prefix, digits = m.groups()
        candidates.append(prefix + digits.zfill(4))

    return candidates

# -----------------------------
# Confidence Scoring
# -----------------------------
# def confidence_score(plate: str, padded: bool = False) -> float:
#     score = 0.0

#     if "BH" in plate:
#         score += 0.4
#     if plate[:2] in VALID_STATES:
#         score += 0.4
#     if plate[-4:].isdigit():
#         score += 0.2
#     if plate[-1].isalpha():
#         score += 0.1
#     if len(plate) >= 9:
#         score += 0.1

#     if padded:
#         score -= 0.1

#     return round(min(max(score, 0.0), 1.0), 2)

def confidence_score(plate: str, padded: bool = False) -> float:
    score = 0.0

    # State / series confidence
    if "BH" in plate:
        score += 0.4
    elif plate[:2] in VALID_STATES:
        score += 0.4

    # Numeric suffix clarity
    if plate[-4:].isdigit():
        score += 0.2

    # Alphabet series handling
    has_alpha_series = any(c.isalpha() for c in plate[4:-4])

    if has_alpha_series:
        score += 0.2
    else:
        # Legacy plate (no alphabet series)
        score += 0.05  # still valid, but lower confidence

    # Length sanity
    if len(plate) >= 9:
        score += 0.1

    # Normalization penalties
    if padded:
        score -= 0.1

    return round(min(max(score, 0.0), 1.0), 2)


# -----------------------------
# Trim Noise Before Anchor
# -----------------------------
def trim_to_anchor(text: str) -> List[str]:
    anchors = []
    for i in range(len(text)):
        window = text[i:]
        if is_valid_anchor(window):
            anchors.append(window)
    return anchors or [text]

# -----------------------------
# MAIN EXTRACTION FUNCTION
# -----------------------------
def extract_indian_plate(ocr_text: str) -> Optional[Tuple[str, float]]:
    # print("ocr_text",ocr_text)
    raw = normalize_text(ocr_text)
    # print("raw",raw)
    anchor_candidates = trim_to_anchor(raw)
    # print("anchor_candidates",anchor_candidates)

    candidates: List[Tuple[str, float]] = []
    # print("candidates",candidates)

    for base in anchor_candidates:

        # 1️⃣ District zero padding
        for district_text in expand_missing_district_zero(base):

            # 2️⃣ Strict grammar check
            if matches_any_strict_grammar(district_text):
                print("returning output")
                return district_text#, confidence_score(district_text)

            # 3️⃣ Numeric suffix zero padding
            for text in expand_missing_suffix_zero(district_text):
                for grammar in PLATE_GRAMMARS:
                    regex = grammar["regex"]
                    mask = grammar["mask"]
                    size = len(mask)

                    for i in range(len(text) - size + 1):
                        window = text[i:i+size]

                        if not is_valid_anchor(window):
                            continue

                        corrected = correct_by_mask(window, mask)
                        # print("corrected",corrected)

                        if regex.fullmatch(corrected):
                            padded = corrected != window
                            # print("before final",corrected)
                            candidates.append(
                                (corrected, confidence_score(corrected, padded))
                            )

    if not candidates:
        return None

    #print("candidates",candidates[0][0])
    #return max(candidates, key=lambda x: (x[1], len(x[0])))
    return candidates[0][0]
