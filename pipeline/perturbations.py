# WHY: one shared module so GSM8K and SVAMP use identical perturbations, and so the
#      validity audit does not have to catch generator bugs by hand.
# PROCESS: constants + five perturbation functions, no side effects at import.
#      Each function takes (text, rng) and returns (new_text, failed).
#      failed=True means the perturbation could not be applied and text is unchanged.
# RESULT: imported by build_gsm8k_perturbed.py, build_svamp_perturbed.py and
#      create_extra_perturbations.py.
#
# Fixes in this version (all verified against failing rows in the Sept 12 audit sample):
#   name_swap: only swap a capitalized word that is not in the extended stoplist and
#      (a) appears at least once NOT at a sentence start, or (b) starts a sentence and
#      is followed by 's or a lowercase word ("Janet's ducks", "Josh runs"). Stops "Two"->"Peter",
#      "Wednesday"->"Emma", "Mrs."->"Frank.", "There"->"Henry".
#   number_paraphrase: skip a number touching . , / : % or $ on either side.
#      Stops "1/4"->"one/four", "1.5"->"1.five", "4,000"->"four,000", "5%"->"five%".
#   sentence_reorder_light: protect Mr./Mrs./Ms./Dr./St. before splitting sentences.
#      Stops "Mr. James on his farm" from becoming its own sentence.
#   Earlier fixes kept: number-free IRRELEVANT list, neutral PREFIXES only.

import re

NAMES = ["Alice","Bob","Carol","David","Emma","Frank","Grace","Henry",
         "Ivy","Jack","Kate","Liam","Mia","Noah","Olivia","Peter"]

DIGITS_TO_WORDS = {str(i): w for i, w in enumerate(
    ["zero","one","two","three","four","five","six","seven","eight","nine",
     "ten","eleven","twelve","thirteen","fourteen","fifteen","sixteen",
     "seventeen","eighteen","nineteen","twenty"])}

STOPWORDS = {
    # sentence starters / function words
    "The","She","He","It","A","An","In","On","At","If","For","How","What","When",
    "Where","Many","Each","Then","After","Before","There","They","This","That",
    "These","Those","His","Her","Their","Its","But","And","Or","So","While","From",
    "To","Of","With","By","As","Now","Once","Since","Until","During","Every","All",
    "Some","Both","Half","Currently","Finally","However","Suddenly","Later","Today",
    "Yesterday","Tomorrow","Last","Next","First","Second","Third","Fourth","Fifth",
    "Which","Who","Whose","Why","Calculate","Assuming","Using","Consider","Given",
    "Well","Compared","Together","Altogether","Instead","Also","Because","Only",
    # number words
    "One","Two","Three","Four","Five","Six","Seven","Eight","Nine","Ten","Eleven",
    "Twelve","Fifteen","Twenty","Thirty","Forty","Fifty","Hundred","Thousand",
    "Dozen","Double","Twice","Triple",
    # days, months, holidays, seasons
    "Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday",
    "January","February","March","April","May","June","July","August","September",
    "October","November","December","Christmas","Easter","Halloween","Thanksgiving",
    "Valentine","Summer","Winter","Spring","Fall","Weekend",
    # titles
    "Mr","Mrs","Ms","Dr","Miss","Uncle","Aunt","Grandma","Grandpa","Prince",
    "Princess","King","Queen","Farmer","Doctor","Captain","Coach",
    # units / misc capitalized non-names common in GSM8K
    "Fahrenheit","Celsius","Miles","Dollars","GB","AC","TV","CD","CDs","PM","AM",
    # capitalized common nouns seen in GSM8K
    "Movie","Farm","School","Center","Team","Class","Store","Bank","Company",
    "Google","Walmart","Instagram","Scrabble","Karate","Cheerios","Rubik",
}

# Distractor sentences: no numbers, no quantity words, nothing usable as an operand.
IRRELEVANT = [
    "It was a sunny day in the park.",
    "The cat sat quietly on the windowsill.",
    "The library was quiet in the afternoon.",
    "Music played softly in the background.",
    "A gentle breeze rustled the leaves.",
]

# Neutral prefixes only: no instruction about how to reason.
PREFIXES = [
    "This is a math problem.",
    "Consider the following situation:",
    "Now solve the following:",
]

_ABBREV = ["Mr.", "Mrs.", "Ms.", "Dr.", "St.", "Jr.", "Sr."]

def _split_sentences(text):
    # Protect abbreviations so "Mr. James" is not split into two sentences.
    t = text.strip()
    for a in _ABBREV:
        t = t.replace(a, a.replace(".", "<DOT>"))
    parts = [x for x in re.split(r"(?<=[.!?])\s+", t) if x]
    return [p.replace("<DOT>", ".") for p in parts]


def name_swap(text, rng):
    sentences = _split_sentences(text)
    starters = set()
    for s in sentences:
        m = re.match(r"\s*([A-Z][a-z]+)\b", s)
        if m: starters.add(m.group(1))
    toks = re.findall(r"\b[A-Z][a-z]+\b", text)
    counts = {}
    for t in toks: counts[t] = counts.get(t, 0) + 1
    # A word qualifies only if it appears somewhere that is NOT a sentence start.
    non_start = {}
    for s in sentences:
        body = re.sub(r"^\s*[A-Z][a-z]+\b", "", s)
        for t in re.findall(r"\b[A-Z][a-z]+\b", body):
            non_start[t] = non_start.get(t, 0) + 1
    # Sentence-start words qualify too if followed by 's or a lowercase word
    # ("Janet's ducks", "Josh runs"), since many problems name the person once, first.
    start_ok = set()
    for s in sentences:
        m = re.match(r"\s*([A-Z][a-z]+)(?:'s|\u2019s)?\s+[a-z]", s)
        if m: start_ok.add(m.group(1))
    pool = set(non_start) | start_ok
    cands = [t for t in pool if t not in STOPWORDS and len(t) > 2
             and t not in NAMES]
    if not cands: return text, True
    n = rng.choice(sorted(cands))
    repl = rng.choice([x for x in NAMES if x != n])
    new = re.sub(rf"\b{re.escape(n)}\b", repl, text)
    return new, new == text


_NUM = re.compile(r"(?<![\d.,/:$%-])\b(\d{1,2})\b(?![.,/:%]\d|[.,/:%])")

def number_paraphrase(text, rng):
    # Standalone small integers only: not part of a decimal, fraction, ratio,
    # percent, comma number, hyphenated form, or dollar amount.
    matches = [m for m in _NUM.finditer(text) if m.group(1) in DIGITS_TO_WORDS]
    # also drop numbers immediately followed by "-" (e.g. "12-hour"): keep them, they are fine,
    # but drop numbers followed by "%" handled above.
    if not matches: return text, True
    pick = rng.sample(matches, k=min(2, len(matches)))
    new = text
    for m in sorted(pick, key=lambda x: x.start(), reverse=True):
        new = new[:m.start()] + DIGITS_TO_WORDS[m.group(1)] + new[m.end():]
    return new, new == text


def irrelevant_context(text, rng):
    return f"{rng.choice(IRRELEVANT)} {text}", False


def question_prefix(text, rng):
    return f"{rng.choice(PREFIXES)} {text}", False


def sentence_reorder_light(text, rng):
    # Swap two adjacent sentences. The last sentence (the question) never moves.
    s = _split_sentences(text)
    if len(s) < 3: return text, True
    i = rng.randint(0, len(s) - 3)
    s[i], s[i+1] = s[i+1], s[i]
    return " ".join(s), False


ORIG_PERTS  = {"name_swap": name_swap, "number_paraphrase": number_paraphrase}
EXTRA_PERTS = {"irrelevant_context": irrelevant_context,
               "question_prefix":    question_prefix,
               "sentence_reorder_light": sentence_reorder_light}