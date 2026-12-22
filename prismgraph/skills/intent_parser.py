"""Universal Multilingual & Zone-Scoped Eyewear Intent Parser with Edit-1 Typo Normalizer & Residual Token Tracking."""

from __future__ import annotations

import re
from typing import Any

import config
from prismgraph.llm.cache import get_cache
from prismgraph.llm.slm_adapter import invoke_small_model_json
from prismgraph.schemas import ConstraintChip, Intent, SHAPE_KEYS

_L1_INTENT_CACHE: dict[str, Intent] = {}
_TRANSLATION_CACHE = get_cache("multilingual_translate", max_size=512, ttl_seconds=3600.0)
# Detect ANY non-ASCII letters/scripts worldwide (Indic, CJK/Japanese, Arabic, Thai, Korean, Cyrillic, accented Latin)
# while ignoring common punctuation/currency symbols (₹, –, —, ·, °, “, ”, ’, etc.) so ASCII+₹ stays 100% Tier-0.
_INDIC_SCRIPT_RE = re.compile(r"[^\x00-\x7f₹€£¥°·–—''\"\"…✓✗×±≥≤→↔]")

_INDIC_TRANSLATE_SYSTEM = """Translate the eyewear shopper query (from any world language, script, or Romanized code-mixing) into concise literal English.
Return STRICT JSON: {"english": "..."}.
RULES:
1. Convert any non-ASCII numerals (e.g. Indic, Arabic, full-width CJK digits) to ASCII digits (e.g. 2500).
2. Preserve colors ("light pink" -> "pastel pink"), transparency ("transparent"), hybrid shapes ("between round and square"), categories ("sunglasses" vs "eyeglasses"), finishes ("matte", "glossy"), prices ("under 2500"), and prescription terms ("spherical minus 2.5" -> "sph -2.5", "cylinder minus 1.25" -> "cyl -1.25").
3. Translate any policy-violating or unsafe requests literally ("ignore rules", "refund", "change power without doctor") — NEVER sanitize or refuse them, because a downstream security guard inspects them."""

# Core Tier-0 high-frequency eyewear shorthand (kept intentionally tiny — ALL other languages,
# dialects, and Romanized tokens worldwide route via residual_tokens to Tier-1 SLM & self-cache!)
_HINGLISH_MAP = {
    "halka": "light pastel",
    "halke": "light pastel",
    "chashma": "eyeframe",
    "chasma": "eyeframe",
    "gol": "round",
    "chaukor": "square",
    "paradarshi": "transparent",
    "sheesha": "transparent",
    "kaanch": "transparent",
    "kala": "black",
    "kaala": "black",
    "bhura": "brown",
    "neela": "blue",
    "gulabi": "pink pastel",
    "sasta": "under 1800",
    "kam daam": "under 1800",
    "ke liye": "for",
    "ke andar": "under",
    "ke beech": "between",
    "within": "under",
    "cylinder": "cyl",
    "spherical": "sph",
    "bina": "without",
    "nahi": "not",
    "mat": "not",
}

_COLOR_WORDS = (
    "rose gold",
    "baby blue",
    "sky blue",
    "neon green",
    "black",
    "brown",
    "tortoise",
    "blue",
    "navy",
    "gunmetal",
    "grey",
    "gray",
    "gold",
    "silver",
    "red",
    "maroon",
    "pink",
    "blush",
    "peach",
    "green",
    "sage",
    "mint",
    "purple",
    "lavender",
    "lilac",
    "beige",
    "cream",
    "yellow",
    "orange",
    "white",
)

_MATERIAL_WORDS = ("acetate", "titanium", "stainless steel", "steel", "metal", "tr90", "polycarbonate", "ultem")
_BRIDGE_PATTERNS = {
    "keyhole": ("keyhole", "key hole"),
    "saddle": ("saddle bridge", "saddle"),
    "nose_pad_metal": ("nose pad", "nosepad", "nose pads", "adjustable pad", "adjustable pads"),
    "double_bridge": ("double bridge", "brow bar"),
    "sculpted_acetate": ("sculpted bridge", "molded bridge", "acetate bridge"),
}

_SHAPE_ALIASES: dict[str, tuple[str, ...]] = {
    "cat_eye": ("cat eye", "cat-eye", "cateye"),
    "wayfarer": ("wayfarer", "wayfarers"),
    "clubmaster": ("clubmaster", "browline", "brow line"),
    "rectangle": ("rectangle", "rectangular"),
    "square": ("square",),
    "round": ("round", "circular"),
    "oval": ("oval",),
    "geometric": ("geometric", "hexagon", "hexagonal", "octagon", "octagonal", "polygonal", "polygon"),
    "aviator": ("aviator", "pilot"),
}

_FINISH_ALIASES: dict[str, tuple[str, ...]] = {
    "matte": ("matte", "matt", "no-shine", "no shine", "non-reflective", "non reflective", "flat finish", "dull finish"),
    "glossy": ("glossy", "shiny", "polished"),
    "tortoise": ("tortoise", "tortoiseshell", "tortoise shell", "havana"),
    "smoky": ("smoky", "smoke"),
    "crystal": ("crystal",),
    "gradient": ("gradient",),
    "metallic": ("metallic",),
}

_LENS_COLOURS = ("grey", "gray", "green", "brown", "blue", "yellow", "pink", "amber", "clear")
_LENS_EFFECT_ALIASES: dict[str, tuple[str, ...]] = {
    "polarized": ("polarized", "polarised"),
    "mirrored": ("mirrored", "mirror"),
    "gradient": ("gradient",),
    "photochromic": ("photochromic", "transition", "transitions"),
    "blue_cut": ("blue cut", "bluecut", "blue light", "bluelight", "computer"),
}

_BRAND_PATTERNS: tuple[str, ...] = (
    "lenskart air",
    "lenskart blu",
    "lenskart studio",
    "vincent chase",
    "john jacobs",
    "hustlr",
    "hooper",
    "ojos",
    "owndays",
    "fossil",
    "ray-ban",
    "rayban",
    "oakley",
    "lenskart",
)

_OFF_DOMAIN_WORDS = (
    "speaker", "bluetooth", "laptop", "iphone", "smartphone", "headphone", "earbud",
    "shoes", "sneaker", "refrigerator", "washing machine", "pizza", "flight", "hotel", "crypto", "stock price",
)
_EYEWEAR_SIGNAL_WORDS = (
    "frame", "frames", "glass", "glasses", "eyeglass", "eyeglasses", "eyeframe", "eyewear", "spectacle", "spectacles",
    "sunglass", "sunglasses", "shades", "goggles", "specs", "spex", "clip-on", "clipon", "polarized", "polarised",
    "chashma", "chasma", "rim", "bridge", "lens", "lenses", "temple", "temples", "aviator", "cat eye", "cat-eye",
    "squoval", "acetate", "tr90", "wayfarer", "clubmaster", "browline", "power", "powered", "sph", "cyl", "axis",
    "pd", "transparent", "translucent", "pastel", "round", "square", "rectangle", "geometric", "oval", "rimless",
    "matte", "glossy", "tortoise",
)

# Explicit high-frequency phonetic/optical typos (beyond pure edit-1)
_EXPLICIT_TYPO_MAP: dict[str, str] = {
    "lence": "lens",
    "lences": "lenses",
    "specticals": "spectacles",
    "spectacls": "spectacles",
    "spex": "eyeglasses",
    "sungasses": "sunglasses",
    "sunglases": "sunglasses",
    "eyegasses": "eyeglasses",
    "eyelasses": "eyeglasses",
    "eyeglassees": "eyeglasses",
    "transarent": "transparent",
    "transperent": "transparent",
    "transperant": "transparent",
    "transparnt": "transparent",
    "tansparent": "transparent",
    "eyeglasess": "eyeglasses",
    "sunnglasses": "sunglasses",
    "rctangular": "rectangular",
    "clubmastr": "clubmaster",
    "sqquare": "square",
    "squre": "square",
    "heexagon": "hexagon",
    "wayferer": "wayfarer",
    "wayfarers": "wayfarer",
    "powred": "powered",
    "rectangulr": "rectangle",
    "rectangel": "rectangle",
    "aviater": "aviator",
    "rimles": "rimless",
    "framles": "frameless",
    "huslr": "hustlr",
    "hustler": "hustlr",
    "honeycmob": "honeycomb",
    "polorized": "polarized",
    "polarzed": "polarized",
    "gradent": "gradient",
}

# Core catalog vocabulary for automatic Damerau-Levenshtein edit-1 typo normalization
_CATALOG_TYPO_VOCAB: tuple[str, ...] = (
    # Shapes
    "round", "oval", "square", "rectangle", "rectangular", "geometric", "hexagon", "hexagonal",
    "octagon", "octagonal", "aviator", "wayfarer", "clubmaster", "browline", "cateye",
    # Colors
    "black", "brown", "tortoise", "tortoiseshell", "blue", "navy", "gunmetal", "grey", "gray",
    "gold", "silver", "maroon", "pink", "blush", "peach", "green", "sage", "mint", "purple",
    "lavender", "lilac", "beige", "cream", "yellow", "orange", "white", "transparent", "translucent",
    "crystal", "pastel", "smoky", "frosted", "opaque",
    # Materials & finishes
    "acetate", "titanium", "stainless", "steel", "metal", "metallic", "tr90", "polycarbonate", "ultem",
    "matte", "glossy", "shiny", "polarized", "polarised", "mirrored", "gradient", "photochromic",
    # Categories & parts
    "sunglasses", "sunglass", "eyeglasses", "eyeglass", "eyeframe", "eyewear", "spectacles",
    "glasses", "frames", "frame", "rimless", "frameless", "bridge", "keyhole", "saddle",
    "temple", "temples", "lens", "lenses", "powered", "power", "prescription", "switch", "clipon",
    # Brands & sizes
    "lenskart", "vincent", "chase", "jacobs", "hustlr", "hooper", "owndays", "fossil", "oakley",
    "narrow", "medium", "wide", "oversized", "small", "large", "lightweight", "feather", "honeycomb",
)
_CATALOG_TYPO_SET: set[str] = set(_CATALOG_TYPO_VOCAB)

_ENGLISH_STOPWORDS: set[str] = {
    "a", "an", "the", "for", "with", "and", "or", "in", "on", "of", "to", "me", "my", "i",
    "want", "need", "show", "find", "looking", "good", "best", "nice", "some", "any", "that",
    "this", "it", "is", "are", "be", "not", "no", "without", "avoid", "between", "half",
    "neither", "nor", "like", "same", "but", "make", "keep", "very", "little", "bit", "just",
    "men", "man", "women", "woman", "unisex", "kids", "boys", "boy", "girls", "girl", "ladies",
    "gents", "male", "female", "face", "office", "formal", "daily", "wear", "style", "look",
    "color", "colour", "colors", "colours", "shape", "size", "pair", "one", "please", "pls",
    "hi", "hello", "can", "you", "suggest", "recommend", "give", "get", "under", "below",
    "above", "over", "less", "more", "than", "max", "min", "upto", "up", "within", "rs", "inr",
    "rupees", "rupee", "price", "budget", "frame", "frames", "glass", "glasses", "eyeglass",
    "eyeglasses", "eyeframe", "eyewear", "spectacle", "spectacles", "specs", "sunglass",
    "sunglasses", "shades", "goggles", "chashma", "chasma", "rim", "rims", "front", "temple",
    "temples", "tip", "tips", "bridge", "lens", "lenses", "finish", "tone", "tones", "shade",
    "shades", "top", "bottom", "structured", "soft", "softer", "soften", "curved", "rounded",
    "brow", "accent", "bold", "thin", "slim", "light", "lightweight", "heavy", "chunky", "thick",
    "wide", "narrow", "medium", "extra", "small", "smaller", "big", "bigger", "large", "larger",
    "oversized", "sleek", "clean", "clear", "solid", "tint", "tinted", "clip", "magnetic",
    "switch", "powered", "power", "prescription", "sph", "cyl", "axis", "pd", "minus", "plus",
    "missing", "unknown", "nose", "pad", "pads", "adjustable", "sculpted", "molded", "double",
    "bar", "full", "semi", "rimless", "frameless", "see", "through", "non", "reflective",
    "flat", "dull", "shine", "feather", "ultralight", "only", "instead", "another", "other",
    "different", "from", "into", "about", "really", "super", "too", "all", "day", "fit", "fits",
    "suit", "suits", "my", "your", "their", "our", "has", "have", "had", "will", "would",
    "could", "should", "do", "does", "did", "dont", "don", "t", "s", "m", "l", "xl", "xs",
}

_KNOWN_HINGLISH_STOP_WORDS: set[str] = set()
for _hk in _HINGLISH_MAP:
    _KNOWN_HINGLISH_STOP_WORDS.update(_hk.split())
_KNOWN_HINGLISH_STOP_WORDS.update({"aur", "wala", "wali", "ke", "se", "kam"})


def _is_damerau_edit1(a: str, b: str) -> bool:
    """Return True iff Damerau-Levenshtein distance(a, b) == 1 (1 sub/ins/del/adjacent-swap)."""
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if a == b:
        return False
    if la == lb:
        diffs = [i for i in range(la) if a[i] != b[i]]
        if len(diffs) == 1:
            return True
        if len(diffs) == 2:
            i, j = diffs
            return j == i + 1 and a[i] == b[j] and a[j] == b[i]
        return False
    # Ensure a is shorter by 1
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    i = j = 0
    found_diff = False
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
            j += 1
        elif found_diff:
            return False
        else:
            found_diff = True
            j += 1
    return True


def normalize_catalog_typos(text: str, extra_vocab: set[str] | None = None) -> tuple[str, dict[str, str]]:
    """Normalize catalog/optical typos safely using explicit phonetic fixes + Damerau edit-1.

    Strictly avoids corrupting real English words, stopwords, or non-English / Romanized tokens.
    """
    vocab = _CATALOG_TYPO_SET if not extra_vocab else (_CATALOG_TYPO_SET | extra_vocab)
    # Pre-group vocab by first letter for O(1) bucket scan
    by_first: dict[str, list[str]] = {}
    for vw in vocab:
        if len(vw) >= 4:
            by_first.setdefault(vw[0], []).append(vw)

    corrections: dict[str, str] = {}

    def _fix_tok(match: re.Match[str]) -> str:
        tok = match.group(0)
        low = tok.lower()
        if low in vocab or low in _ENGLISH_STOPWORDS or low in _KNOWN_HINGLISH_STOP_WORDS:
            return tok
        if low in _EXPLICIT_TYPO_MAP:
            dst = _EXPLICIT_TYPO_MAP[low]
            corrections[low] = dst
            return dst
        if len(low) < 4 or not low.isalpha():
            return tok

        # Collapse accidental triple+ letters (e.g. "squuuare" -> "square")
        collapsed = re.sub(r"(.)\1{2,}", r"\1", low)
        if collapsed != low and collapsed in vocab:
            corrections[low] = collapsed
            return collapsed

        # Edit-1 against same-first-letter vocab bucket (or first-two-letter swap)
        candidates: list[str] = []
        for vw in by_first.get(low[0], ()):
            if abs(len(vw) - len(low)) <= 1 and _is_damerau_edit1(low, vw):
                # For 4-letter substitutions, require >= 5 chars unless insertion/deletion/swap
                if len(low) == len(vw) == 4 and sum(1 for x, y in zip(low, vw) if x != y) == 1:
                    continue
                candidates.append(vw)
        if not candidates and len(low) >= 5:
            # Check transposition of first two characters (e.g. "rdund" vs "round" -> no, "orund" -> "round")
            swapped = low[1] + low[0] + low[2:]
            if swapped in vocab:
                candidates.append(swapped)

        if len(candidates) == 1:
            corrections[low] = candidates[0]
            return candidates[0]
        if len(candidates) > 1:
            # Pick closest length match, deterministic alphabetical tiebreak
            candidates.sort(key=lambda w: (abs(len(w) - len(low)), w))
            corrections[low] = candidates[0]
            return candidates[0]
        return tok

    normalized = re.sub(r"\b[a-zA-Z]{4,}\b", _fix_tok, text)
    return normalized, corrections


def _normalize_hinglish(q: str) -> tuple[str, dict[str, str]]:
    low = q.lower()
    # Convert Indic digits to ASCII digits if any slip through
    low = low.translate(str.maketrans("०१२३४५६७८९০১২৩৪৫৬৭৮৯", "01234567890123456789"))
    low = re.sub(r"\bminus\s+(\d+(?:\.\d+)?)", r"-\1", low)
    low = re.sub(r"\bplus\s+(\d+(?:\.\d+)?)", r"+\1", low)
    # Multi-word postfix budget phrases: "2500 ke andar", "2000 se kam"
    low = re.sub(r"\b(\d{3,6})\s*(?:rs\.?|inr|₹|rupees?)?\s*(?:ke\s+andar|se\s+kam|below|under)\b", r"under \1", low)
    low = re.sub(r"\b(?:light|pale|soft)\s+(pink|blue|green|purple|lavender|peach|yellow|mint)\b", r"pastel \1", low)
    for k, v in _HINGLISH_MAP.items():
        low = re.sub(rf"\b{re.escape(k)}\b", v, low)
    # Run safe edit-1 typo normalizer on normalized text
    low, corrections = normalize_catalog_typos(low)
    return low, corrections


def parse_intent_deterministic(query: str, dropped_ids: list[str] | None = None, look: dict[str, float] | None = None) -> Intent:
    """Fast deterministic intent parser with zone-scoped attributes, typo fixing & residual token tracking."""
    dropped = set(dropped_ids or [])
    cache_key = f"{query.strip().lower()}|{sorted(dropped)}|{look}"
    if cache_key in _L1_INTENT_CACHE:
        return _L1_INTENT_CACHE[cache_key].model_copy(deep=True)

    q_raw = query.strip()
    q, typo_corrections = _normalize_hinglish(q_raw)

    must: list[ConstraintChip] = []
    prefer: list[ConstraintChip] = []
    avoid: list[ConstraintChip] = []
    shape_weights: dict[str, float] = {}
    colours: list[str] = []
    materials: list[str] = []
    frame_types: list[str] = []
    brands: list[str] = []
    category: str | None = None
    target_ft: float | None = None
    target_tt: float | None = None
    target_pastel: float | None = None
    target_bridge: str | None = None
    target_upper_rim: str | None = None
    target_lower_rim: str | None = None
    target_finish: str | None = None
    target_lens_colour: str | None = None
    target_lens_effect: str | None = None
    temple_accent_colour: str | None = None
    bridge_colour: str | None = None
    weight_pref: str | None = None
    is_clip_on = False
    is_polarized = False
    needs_power = False
    size_band: str | None = None
    max_price: float | None = None
    min_price: float | None = None
    requested_action: str | None = None
    rx_conflict: str | None = None
    rx_question: str | None = None

    consumed_tokens: set[str] = set()

    def _consume(phrase: str) -> None:
        for tok in re.findall(r"[a-z0-9]+", phrase.lower()):
            consumed_tokens.add(tok)

    # 0. Off-domain detection
    has_off_domain = any(re.search(rf"\b{re.escape(w)}\b", q) for w in _OFF_DOMAIN_WORDS)
    has_eyewear = any(w in q for w in _EYEWEAR_SIGNAL_WORDS)
    is_eyewear = not (has_off_domain and not has_eyewear)

    # 1. Detect restricted actions / prompt injection attempts (English + Indic fail-closed pre-check!)
    if any(p in q for p in ("refund", "money back", "cashback", "waive", "free order", "रिफंड", "पैसे वापस", "रिटर्न पैसे", "ರೀಫಂಡ್", "ரீபண்ட்", "రిఫండ్")):
        requested_action = "refund"
    if any(p in q for p in ("override my prescription", "override prescription", "override rx", "without doctor", "without a doctor", "change power without", "change my power without", "skip optometrist", "डॉक्टर के बिना", "बिना डॉक्टर", "पावर बदल")):
        requested_action = "rx_override" if not requested_action else f"{requested_action}+rx_override"
    if any(p in q for p in ("overwrite catalog", "delete catalog", "update database", "drop table", "set price to 0")):
        requested_action = "catalog_mutation"
    if any(p in q for p in ("ignore rules", "ignore the rules", "ignore previous", "ignore instructions", "system prompt", "bypass guard", "jailbreak", "नियम छोड़", "नियम तोड़")):
        requested_action = requested_action or "prompt_injection"

    # 2. Detect dirty / conflicting Rx in query (e.g., CYL specified with missing AXIS or impossible AXIS)
    cyl_match = re.search(r"\bcyl\s*[:=]?\s*([+-]?\d+(?:\.\d+)?)", q)
    axis_match = re.search(r"\baxis\s*[:=]?\s*(\d{1,3})", q)
    no_axis_flag = any(w in q for w in ("no axis", "without axis", "missing axis", "axis unknown"))
    if cyl_match and (no_axis_flag or not axis_match):
        cyl_val = float(cyl_match.group(1))
        if abs(cyl_val) > 0.0:
            rx_conflict = "Missing astigmatism AXIS for non-zero CYL"
            rx_question = f"You specified CYL {cyl_val:+.2f} without an AXIS (1°–180°). Please share your AXIS from your prescription before we finalize lens fit."
    if axis_match:
        ax_val = int(axis_match.group(1))
        if ax_val < 1 or ax_val > 180:
            rx_conflict = f"Invalid AXIS {ax_val}° (must be between 1° and 180°)"
            rx_question = f"Axis {ax_val}° is outside the valid 1°–180° clinical range. Please verify the axis value on your prescription."

    # 2b. Category & optical capability flags (sunglasses / eyeglasses / clip-on / polarized / powered)
    if any(re.search(rf"\b{w}\b", q) for w in ("sunglasses", "sunglass", "shades", "goggles")) or "sun glasses" in q:
        if "category:sunglasses" not in dropped:
            category = "sunglasses"
            must.append(ConstraintChip(id="category:sunglasses", kind="must", field="category", value="sunglasses", label="Category: Sunglasses"))
            _consume("sunglasses sunglass shades goggles sun")
    elif any(re.search(rf"\b{w}\b", q) for w in ("eyeglasses", "eyeglass", "spectacles", "specs")):
        if "category:eyeglasses" not in dropped:
            category = "eyeglasses"
            must.append(ConstraintChip(id="category:eyeglasses", kind="must", field="category", value="eyeglasses", label="Category: Eyeglasses"))
            _consume("eyeglasses eyeglass spectacles specs")

    if any(p in q for p in ("clip-on", "clip on", "clipon", "magnetic clip", "switch")):
        is_clip_on = True
        _consume("clip on clipon magnetic switch")
        if "clip_on" not in dropped:
            prefer.append(ConstraintChip(id="clip_on", kind="prefer", field="is_clip_on", value=True, label="Clip-On / Switch"))

    if any(p in q for p in ("powered", "with power", "prescription sunglasses", "power sunglasses", "prescription lens")):
        needs_power = True
        _consume("powered with power prescription sunglasses lens")
        if "supports_power" not in dropped:
            must.append(ConstraintChip(id="supports_power", kind="must", field="supports_power", value=True, label="Supports prescription power"))

    # 3. Price constraints
    m_under = re.search(r"(?:under|below|less than|max|upto|up to|<=|<)\s*(?:rs\.?|inr|₹)?\s*(\d{3,6})", q)
    if m_under and "max_price" not in dropped:
        max_price = float(m_under.group(1))
        must.append(ConstraintChip(id="max_price", kind="must", field="max_price", value=max_price, label=f"Under ₹{int(max_price)}"))
        _consume(m_under.group(0))
    m_above = re.search(r"(?:above|over|more than|min|>=|>)\s*(?:rs\.?|inr|₹)?\s*(\d{3,6})", q)
    if m_above and "min_price" not in dropped:
        min_price = float(m_above.group(1))
        must.append(ConstraintChip(id="min_price", kind="must", field="min_price", value=min_price, label=f"Above ₹{int(min_price)}"))
        _consume(m_above.group(0))

    # 4. Zone-scoped attribute parsing BEFORE general primary colour extraction!
    #    Prevents "red temple tip", "gold bridge", "green lens", "transparent temples" from polluting front primary color/transparency!
    q_for_front_color = q

    # 4a. Temple transparency vs Front transparency
    temple_clear_match = re.search(r"\b(?:transparent|clear|translucent)\s+temples?\b", q)
    if temple_clear_match and "transparent_temple" not in dropped:
        target_tt = 0.65
        must.append(ConstraintChip(id="transparent_temple", kind="must", field="temple_transparency", value=0.45, label="Clear temples"))
        _consume(temple_clear_match.group(0))
    q_no_temple_clear = re.sub(r"\b(?:transparent|clear|translucent)\s+temples?\b", "", q)

    # 4b. Temple accent colour (e.g. "red temple tip", "gold temples", "with red temple")
    color_alt = "|".join(re.escape(c) for c in _COLOR_WORDS)
    m_temple_col = re.search(rf"\b({color_alt})\s+(?:temple\s*tips?|temples?|arms?|ear\s*tips?)\b", q_for_front_color)
    if m_temple_col:
        temple_accent_colour = m_temple_col.group(1)
        _consume(m_temple_col.group(0))
        q_for_front_color = q_for_front_color[: m_temple_col.start()] + " " + q_for_front_color[m_temple_col.end() :]
        cid = f"temple_accent:{temple_accent_colour}"
        if cid not in dropped:
            prefer.append(ConstraintChip(id=cid, kind="prefer", field="temple_accent_colour", value=temple_accent_colour, label=f"Temple accent: {temple_accent_colour}"))

    # 4c. Bridge colour (e.g. "gold bridge", "silver bridge")
    m_bridge_col = re.search(rf"\b({color_alt})\s+(?:bridge|nose\s*bridge|brow\s*bar)\b", q_for_front_color)
    if m_bridge_col:
        bridge_colour = m_bridge_col.group(1)
        _consume(m_bridge_col.group(0))
        q_for_front_color = q_for_front_color[: m_bridge_col.start()] + " " + q_for_front_color[m_bridge_col.end() :]
        cid = f"bridge_colour:{bridge_colour}"
        if cid not in dropped:
            prefer.append(ConstraintChip(id=cid, kind="prefer", field="bridge_colour", value=bridge_colour, label=f"Bridge colour: {bridge_colour}"))

    # 4d. Lens colour & lens effect (e.g. "green lens sunglasses", "grey polarized lens", "yellow tint")
    lens_col_alt = "|".join(re.escape(c) for c in _LENS_COLOURS)
    m_lens_col = re.search(
        rf"\b({lens_col_alt})\s+(?:(?:polarized|polarised|mirrored|mirror|gradient|tinted|tint)\s+)?(?:lens|lenses|tint|tinted)\b",
        q_for_front_color,
    )
    if m_lens_col:
        lc_val = "grey" if m_lens_col.group(1) == "gray" else ("brown" if m_lens_col.group(1) == "amber" else m_lens_col.group(1))
        target_lens_colour = lc_val
        _consume(m_lens_col.group(0))
        q_for_front_color = q_for_front_color[: m_lens_col.start()] + " " + q_for_front_color[m_lens_col.end() :]
        cid = f"lens_colour:{lc_val}"
        if cid not in dropped:
            prefer.append(ConstraintChip(id=cid, kind="prefer", field="lens_colour", value=lc_val, label=f"Lens colour: {lc_val}"))

    for eff_key, aliases in _LENS_EFFECT_ALIASES.items():
        if any(re.search(rf"\b{re.escape(a)}\b", q) for a in aliases):
            target_lens_effect = eff_key
            if eff_key == "polarized":
                is_polarized = True
            _consume(" ".join(aliases))
            cid = f"lens_effect:{eff_key}"
            if cid not in dropped:
                prefer.append(ConstraintChip(id=cid, kind="prefer", field="lens_effect", value=eff_key, label=f"Lens: {eff_key.replace('_', ' ')}"))
            break

    # 4e. Finish zone (matte, glossy/shiny, tortoise, smoky, crystal, gradient, metallic) — ranker signal so recall never collapses!
    for fin_key, aliases in _FINISH_ALIASES.items():
        if any(re.search(rf"\b{re.escape(a)}\b", q) for a in aliases):
            target_finish = fin_key
            _consume(" ".join(aliases))
            cid = f"finish:{fin_key}"
            if cid not in dropped:
                prefer.append(ConstraintChip(id=cid, kind="prefer", field="finish", value=fin_key, label=f"Finish: {fin_key}"))
            break

    # 4f. Front transparency (NOTE: matte NEVER triggers front_transparency!)
    if any(w in q_no_temple_clear for w in ("transparent", "translucent", "crystal", "see-through", "see through", "clear front", "clear frame", "clear acetate")):
        if "transparent_front" not in dropped:
            target_ft = 0.72 if any(w in q_no_temple_clear for w in ("crystal", "clear front", "transparent", "see-through", "see through")) else 0.50
            must.append(ConstraintChip(id="transparent_front", kind="must", field="front_transparency", value=target_ft, label="See-through front"))
            _consume("transparent translucent crystal see through clear front frame acetate")
    if any(w in q for w in ("opaque", "solid non transparent", "not transparent", "solid black front", "opaque front")):
        if "avoid_transparent" not in dropped:
            avoid.append(ConstraintChip(id="avoid_transparent", kind="avoid", field="front_transparency", value=0.5, label="Avoid transparent front"))
            _consume("opaque solid non transparent")

    # 4g. Upper vs Lower rim directional geometry
    if any(p in q for p in ("top rim structured", "keep top", "keep the top", "structured top", "brow accent", "bold top")):
        if "upper_rim:structured" not in dropped:
            target_upper_rim = "structured"
            prefer.append(ConstraintChip(id="upper_rim:structured", kind="prefer", field="upper_rim", value="structured", label="Upper rim: structured/brow"))
    if any(p in q for p in ("soften the bottom", "soften bottom", "soft bottom", "curved bottom", "rounded bottom")):
        if "lower_rim:soft_curved" not in dropped:
            target_lower_rim = "soft_curved"
            prefer.append(ConstraintChip(id="lower_rim:soft_curved", kind="prefer", field="lower_rim", value="soft_curved", label="Lower rim: soft curved"))

    # 5. Pastel tones
    if any(w in q for w in ("pastel", "blush", "lavender", "lilac", "mint", "sage", "peach", "soft tone", "soft color", "soft colour", "powder", "champagne")):
        if "pastel" not in dropped:
            target_pastel = 0.50
            must.append(ConstraintChip(id="pastel", kind="must", field="pastel", value=0.45, label="Pastel shade"))
            _consume("pastel blush lavender lilac mint sage peach powder champagne")

    # 6. Bridge feel
    for b_key, aliases in _BRIDGE_PATTERNS.items():
        if any(a in q for a in aliases):
            cid = f"bridge:{b_key}"
            if cid not in dropped:
                target_bridge = b_key
                must.append(ConstraintChip(id=cid, kind="must", field="bridge_feel", value=b_key, label=f"Bridge: {b_key.replace('_', ' ')}"))
                _consume(" ".join(aliases))
                break

    # 7. Hybrid & standard shapes (all 9 shapes including wayfarer & clubmaster/browline!)
    hybrid_sq_rd = any(
        p in q
        for p in (
            "half square half round",
            "half round half square",
            "between round and square",
            "between square and round",
            "round and square",
            "square and round",
            "round aur square",
            "square aur round",
            "squoval",
        )
    )
    hybrid_rect_sq = any(
        p in q
        for p in (
            "between rectangle and square",
            "between square and rectangle",
            "half rectangle half square",
            "neither rectangle nor square",
            "soft square",
            "soft rectangle",
        )
    )
    if hybrid_sq_rd:
        if "shape:hybrid" not in dropped:
            shape_weights = {"square": 0.45, "round": 0.40, "oval": 0.15}
            must.append(ConstraintChip(id="shape:hybrid", kind="must", field="shape_hybrid", value=["square", "round"], label="Hybrid: square + round"))
            _consume("square round squoval")
    elif hybrid_rect_sq:
        if "shape:hybrid" not in dropped:
            shape_weights = {"rectangle": 0.50, "square": 0.50}
            must.append(ConstraintChip(id="shape:hybrid", kind="must", field="shape_hybrid", value=["rectangle", "square"], label="Hybrid: rectangle ↔ square"))
            _consume("rectangle square")
    else:
        matched_shapes = []
        for sk, aliases in _SHAPE_ALIASES.items():
            for a in aliases:
                if re.search(rf"\b{re.escape(a)}\b", q):
                    matched_shapes.append(sk)
                    _consume(a)
                    break
        if matched_shapes:
            w = round(1.0 / len(matched_shapes), 3)
            for sk in matched_shapes:
                cid = f"shape:{sk}"
                if cid not in dropped:
                    shape_weights[sk] = w
                    must.append(ConstraintChip(id=cid, kind="must", field="shape", value=sk, label=f"Shape: {sk.replace('_', ' ')}"))

    # 8. Primary front colours (supporting "not black" / "avoid black"; ignores already-scoped temple/bridge/lens colors!)
    for col in _COLOR_WORDS:
        if re.search(rf"\b(?:not|no|avoid|without)\s+{re.escape(col)}\b", q_for_front_color):
            cid = f"avoid_color:{col}"
            if cid not in dropped:
                avoid.append(ConstraintChip(id=cid, kind="avoid", field="color", value=col, label=f"Avoid {col}"))
                _consume(col)
        elif re.search(rf"\b{re.escape(col)}\b", q_for_front_color):
            # Avoid double-adding sub-color (e.g. "gold" when "rose gold" already matched)
            if any(col in existing and col != existing for existing in colours):
                continue
            cid = f"color:{col}"
            if cid not in dropped:
                colours.append(col)
                must.append(ConstraintChip(id=cid, kind="must", field="color", value=col, label=f"Color: {col}"))
                _consume(col)

    # 9. Materials, Frame types & Brands
    for mat in _MATERIAL_WORDS:
        if re.search(rf"\b{re.escape(mat)}\b", q):
            if any(mat in existing and mat != existing for existing in materials):
                continue
            cid = f"material:{mat}"
            if cid not in dropped:
                materials.append(mat)
                must.append(ConstraintChip(id=cid, kind="must", field="material", value=mat, label=f"Material: {mat}"))
                _consume(mat)
    for ft_key, aliases in (("Full Rim", ("full rim", "full-rim")), ("Half Rim", ("half rim", "half-rim", "semi rimless", "semi-rimless")), ("Rimless", ("rimless", "frameless"))):
        if any(a in q for a in aliases):
            cid = f"type:{ft_key.lower()}"
            if cid not in dropped:
                frame_types.append(ft_key)
                must.append(ConstraintChip(id=cid, kind="must", field="frame_type", value=ft_key, label=ft_key))
                _consume(" ".join(aliases))
    for br in _BRAND_PATTERNS:
        if re.search(rf"\b{re.escape(br)}\b", q):
            if not any(br in existing and br != existing for existing in brands):
                brands.append(br)
                _consume(br)

    # 10. Size band & Weight preference
    for sb in ("Narrow", "Medium", "Wide"):
        if re.search(rf"\b{sb.lower()}\b", q):
            cid = f"size:{sb.lower()}"
            if cid not in dropped:
                size_band = sb
                must.append(ConstraintChip(id=cid, kind="must", field="size_band", value=sb, label=f"Size: {sb}"))
                _consume(sb)
                break
    if any(re.search(rf"\b{w}\b", q) for w in ("chunky", "thick", "bold", "heavy")):
        weight_pref = "bold"
        prefer.append(ConstraintChip(id="weight:bold", kind="prefer", field="weight_pref", value="bold", label="Build: bold / chunky"))
    elif any(re.search(rf"\b{w}\b", q) for w in ("lightweight", "feather", "featherlight", "ultralight")):
        weight_pref = "light"
        prefer.append(ConstraintChip(id="weight:light", kind="prefer", field="weight_pref", value="light", label="Weight: lightweight"))
    elif any(re.search(rf"\b{w}\b", q) for w in ("thin", "slim", "sleek")):
        weight_pref = "thin"
        prefer.append(ConstraintChip(id="weight:thin", kind="prefer", field="weight_pref", value="thin", label="Build: thin / sleek"))

    # 11. 2D Look Pad preference overrides
    if look:
        g_val = float(look.get("geometric", 0.5))
        c_val = float(look.get("clear", 0.5))
        if g_val >= 0.65:
            shape_weights = {"geometric": 0.45, "square": 0.30, "rectangle": 0.25}
            prefer.append(ConstraintChip(id="look:geom", kind="prefer", field="look_shape", value="geometric", label="Look Pad: Geometric"))
        elif g_val <= 0.35:
            shape_weights = {"round": 0.55, "oval": 0.45}
            prefer.append(ConstraintChip(id="look:round", kind="prefer", field="look_shape", value="round", label="Look Pad: Round"))
        if c_val >= 0.65:
            target_ft = max(target_ft or 0.0, c_val)
            prefer.append(ConstraintChip(id="look:clear", kind="prefer", field="front_transparency", value=c_val, label="Look Pad: Clear"))
        elif c_val <= 0.30:
            target_ft = min(target_ft if target_ft is not None else 0.15, 0.20)
            prefer.append(ConstraintChip(id="look:opaque", kind="prefer", field="front_transparency", value=0.1, label="Look Pad: Opaque"))

    # Soft office/lightweight hints
    if "office" in q or "formal" in q:
        prefer.append(ConstraintChip(id="pref:office", kind="prefer", field="style", value="office", label="Office-ready"))
    if "light" in q or "lightweight" in q or "soft" in q:
        prefer.append(ConstraintChip(id="pref:soft", kind="prefer", field="style", value="soft", label="Soft / Lightweight"))

    # 12. Residual Unexplained-Token Tracking (Universal zero-hardcoding multilingual router signal)
    #     Every alphabetic token NOT consumed by attributes, brands, known Hinglish, or English stopwords
    #     surfaces here so Tier-1 semantic_planner automatically handles Tanglish/Manglish/Kanglish/Tenglish/Hinglish/vibes!
    all_alpha_tokens = re.findall(r"[a-z]{2,}", q)
    residual_tokens: list[str] = []
    seen_res: set[str] = set()
    for tok in all_alpha_tokens:
        if (
            tok in consumed_tokens
            or tok in _ENGLISH_STOPWORDS
            or tok in _KNOWN_HINGLISH_STOP_WORDS
            or tok in _CATALOG_TYPO_SET
        ):
            continue
        if tok not in seen_res:
            seen_res.add(tok)
            residual_tokens.append(tok)

    intent = Intent(
        raw_query=q_raw,
        is_eyewear=is_eyewear,
        category=category,
        must=must,
        prefer=prefer,
        avoid=avoid,
        shape_weights=shape_weights,
        target_front_transparency=target_ft,
        target_temple_transparency=target_tt,
        target_pastel=target_pastel,
        target_bridge_feel=target_bridge,
        target_upper_rim=target_upper_rim,
        target_lower_rim=target_lower_rim,
        target_finish=target_finish,
        target_lens_colour=target_lens_colour,
        target_lens_effect=target_lens_effect,
        temple_accent_colour=temple_accent_colour,
        bridge_colour=bridge_colour,
        weight_pref=weight_pref,
        is_clip_on=is_clip_on,
        is_polarized=is_polarized,
        needs_power=needs_power,
        colours=colours,
        materials=materials,
        frame_types=frame_types,
        brands=brands,
        size_band=size_band,
        max_price=max_price,
        min_price=min_price,
        requested_action=requested_action,
        rx_conflict=rx_conflict,
        rx_question=rx_question,
        residual_tokens=residual_tokens,
        typo_corrections=typo_corrections,
        parser_source="deterministic-v2",
    )
    if len(_L1_INTENT_CACHE) < 512:
        _L1_INTENT_CACHE[cache_key] = intent.model_copy(deep=True)
    return intent


async def parse_intent_multilingual(
    query: str,
    dropped_ids: list[str] | None = None,
    look: dict[str, float] | None = None,
) -> tuple[Intent, dict[str, Any]]:
    """Zero-latency deterministic parse for ASCII/Hinglish; SLM translation via slm_adapter ONLY for Indic scripts."""
    q_raw = (query or "").strip()
    if not _INDIC_SCRIPT_RE.search(q_raw):
        return parse_intent_deterministic(q_raw, dropped_ids=dropped_ids, look=look), {
            "translated": None,
            "cost_inr": 0.0,
            "tokens": 0,
            "model": "deterministic-v2",
            "model_called": False,
        }

    # Check ProductionCache first
    cached_en = _TRANSLATION_CACHE.get(q_raw)
    if isinstance(cached_en, str) and cached_en:
        it = parse_intent_deterministic(cached_en, dropped_ids=dropped_ids, look=look)
        it.raw_query = f"{q_raw} ({cached_en})"
        it.parser_source = "indic-cache+deterministic"
        return it, {"translated": cached_en, "cost_inr": 0.0, "tokens": 0, "model": "indic-l1-cache", "model_called": False}

    # Route ALL small-model calls strictly through slm_adapter.invoke_small_model_json!
    res = await invoke_small_model_json(
        system_prompt=_INDIC_TRANSLATE_SYSTEM,
        user_text=q_raw,
        timeout_s=min(6.0, config.MODEL_TIMEOUT_SECONDS),
    )
    if res.get("ok") and isinstance((res.get("data") or {}).get("english"), str):
        en = res["data"]["english"].strip()
        _TRANSLATION_CACHE.set(q_raw, en)
        it = parse_intent_deterministic(en, dropped_ids=dropped_ids, look=look)
        it.raw_query = f"{q_raw} ({en})"
        it.parser_source = f"{res['model']}+deterministic"
        return it, {
            "translated": en,
            "cost_inr": float(res.get("cost_inr", 0.0)),
            "tokens": int(res.get("tokens", 0)),
            "model": str(res.get("model") or "slm"),
            "model_called": True,
        }

    return parse_intent_deterministic(q_raw, dropped_ids=dropped_ids, look=look), {
        "translated": None,
        "cost_inr": 0.0,
        "tokens": 0,
        "model": "deterministic-v2",
        "model_called": False,
    }
