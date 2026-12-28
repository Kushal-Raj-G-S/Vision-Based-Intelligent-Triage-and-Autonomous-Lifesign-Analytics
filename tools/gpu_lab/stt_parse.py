"""Turn a raw speech transcript into the field the kiosk asked for (pure functions)."""
import difflib
import re

_NAME_LEAD = re.compile(
    r"^\s*(?:hi|hello|hey)?[\s,]*(?:my\s+name\s+is|my\s+name's|name\s+is|this\s+is|it\s+is|it's|"
    r"i\s+am|i'm|im|call\s+me|myself|they\s+call\s+me|you\s+can\s+call\s+me)(?:\s+|$)", re.I)
_NAME_TAIL = re.compile(r"\s*(?:\b(?:sir|madam|please|thanks|thank\s+you)\b)\s*$", re.I)


# What Whisper writes when it is given breathing, a fan or silence. Never an answer to any of our questions.
_INVENTED = {"thank you", "thank you very much", "thank you so much", "thanks", "thanks for watching", "thank you for watching", "you", "bye",
             "bye bye", "the end", "please subscribe", "hmm", "mm", "mhm", "uh", "um", "oh", "ah", "so"}


def drop_invented(text, prompt="", confidence=1.0):
    """Remove what the model made up: stock phrases, its own instructions read back (it does that on noise), very unsure guesses."""
    words = re.findall(r"[a-z]+", text.lower())
    if " ".join(words) in _INVENTED or words[:2] == ["the", "patient"] or confidence < 0.25:
        return ""
    if len(words) >= 9 and len(set(words)) < len(words) / 2:          # the same words over and over
        return ""
    if len(words) >= 5 and " ".join(words) in " ".join(re.findall(r"[a-z]+", prompt.lower())):
        return ""
    return text


def _cap(w):                          # D'souza -> D'Souza, anne-marie -> Anne-Marie
    return re.sub(r"(^|[-'])([a-z])", lambda m: m.group(1) + m.group(2).upper(), w.lower())


def _alike(a, b):
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()


def parse_name(text):
    """'My name is Kushal, K-U-S-H-A-L, Raj G S.' -> 'Kushal Raj G S'. Three or more single letters in a row are a word being
    spelled (it wins over the similar word that was spoken); one or two are initials, common in South Indian names."""
    t = _NAME_LEAD.sub("", text.strip())
    t = _NAME_TAIL.sub("", t)
    t = re.sub(r"\b([a-z])\s+(?:for|as\s+in)\s+[a-z]+", r"\1", t, flags=re.I)          # K for king
    t = re.sub(r"\bdouble[\s-]+([a-z])\b", r"\1 \1", t, flags=re.I)
    t = re.sub(r"(?<![A-Za-z'])([A-Za-z])[-.,]+(?=\s*[A-Za-z](?![A-Za-z]))", r"\1 ", t)     # K-U-S -> K U S
    t = re.sub(r"[^A-Za-z .'\-]", " ", t)
    words, letters = [], []

    def flush():
        if len(letters) >= 3:
            w = _cap("".join(letters))
            near = max(range(len(words)), key=lambda k: _alike(words[k], w), default=None)
            if near is not None and _alike(words[near], w) >= 0.5:
                words[near] = w
            else:
                words.append(w)
        else:
            words.extend(c.upper() for c in letters)
        letters.clear()

    for w in t.replace(".", " ").split():
        w = w.strip("-'")
        if len(w) == 1:
            letters.append(w)
        elif 2 <= len(w) <= 3 and w.isalpha() and not re.search(r"[aeiouy]", w, re.I) and w.lower() not in ("md", "mr", "mrs", "ms", "dr", "st"):
            letters.extend(w)                  # "Raj GS": initials written as one word
        elif w:
            flush(); words.append(_cap(w))
    flush()
    while words and words[-1].lower() in ("is", "and", "the", "ok", "okay"):
        words.pop()
    words = [w for i, w in enumerate(words) if i == 0 or len(w) == 1 or w != words[i - 1]]     # "Kushal, KUSHAL": said, then spelled
    return " ".join(words)[:60] or None


_NOT_A_NAME = re.compile(
    r"\b(?:my\s+name\s+(?:is|was)|the\s+name\s+(?:is|was)|name\s+(?:is|was)|that'?s|that\s+is|this\s+is|it'?s|it\s+is|it\s+should\s+be|should\s+be|"
    r"not\s+(?:right|correct|like\s+that)|no|nope|nah|not|wrong|incorrect|sorry|actually|change|it|again|try|please|let\s+me|i\s+said|i\s+will|i'?ll|say|"
    r"spelled|spelling|spell|like\s+this|correct|right|yes|yeah|ok|okay|name|is|was|but|one|more|time)\b", re.I)


_CHATTER = re.compile(r"\b(?:what|where|when|why|who|how|can|could|do|does|did|have|has|had|want|need|the|to|for|from|with|you|your|we|they|he|she|them|here|"
                      r"there|come|go|going|wait|look|see|tell|told|think|know|because|if|then|thing|doctor|hospital|machine|screen)\b", re.I)


def parse_confirm(text):
    """Answer to 'Is that right?': yes, no, or the name again (said or spelled)."""
    answer = parse_yesno(text)
    name = None if answer == "yes" else parse_name(_NOT_A_NAME.sub(" ", text))
    if name and (len(re.sub(r"[^A-Za-z]", "", name)) < 2 or _CHATTER.search(name) or len([w for w in name.split() if len(w) > 1]) > 5):
        name = None                        # people talking nearby must not overwrite a name that was right
    return {"answer": answer, "name": name}


_ONES = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
         "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
         "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
         "eighty": 80, "ninety": 90}


def parse_age(text):
    """Returns (age_in_years or None, months or None). '6 months' -> (0, 6)."""
    t = text.lower().replace("-", " ")
    m = re.search(r"\b(\d{1,3})\b", t)
    n = int(m.group(1)) if m else None
    if n is None:
        total, seen = 0, False
        for w in re.findall(r"[a-z]+", t):
            if w in _TENS:
                total += _TENS[w]; seen = True
            elif w in _ONES:
                total += _ONES[w]; seen = True
            elif w == "hundred" and seen:
                total = max(total, 1) * 100
        n = total if seen else None
    if n is None or n > 120:
        return None, None
    if re.search(r"\bmonths?\b", t) and not re.search(r"\byears?\b", t):
        return 0, n
    return n, None


def parse_sex(text):
    t = text.lower()
    if re.search(r"prefer not|rather not|don'?t want|skip|not say", t):
        return "unspecified"
    if re.search(r"\b(female|woman|girl|lady|she)\b", t):
        return "female"
    if re.search(r"\b(male|man|boy|gentleman|he)\b", t):
        return "male"
    if re.search(r"\b(other|non.?binary|trans)\b", t):
        return "other"
    return None


def parse_yesno(text):
    t = text.lower()
    if re.search(r"\b(no|nope|nah|wrong|incorrect|not right|not correct|change)\b", t):
        return "no"
    if re.search(r"\b(yes|yeah|yep|yup|correct|right|sure|ok|okay|that'?s it|exactly|affirmative)\b", t):
        return "yes"
    return None


PARSERS = {"name": parse_name, "age": parse_age, "sex": parse_sex, "yesno": parse_yesno, "confirm": parse_confirm}
