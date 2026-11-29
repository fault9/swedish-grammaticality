"""Synthetic grammatical errors for Swedish.

Each error rule is a small function that takes a parsed passage (spaCy, UD morphology and
dependencies) and introduces one error of a specific type, or returns None when the passage
offers no place for that error. The error types and their sampling weights follow the
`error` field of the organisers' toy data, and the score labels follow the toy data's
scores per number of errors.

Error rules only touch tokens no earlier error rule has touched, so several errors in one
passage never interfere with each other.
"""

import random
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field

from spacy.tokens import Doc, Token

# Toy data: mean score of texts with 0, 1, 2 and 3 annotated errors.
SCORE_BY_ERRORS = {0: 0.95, 1: 0.39, 2: 0.23, 3: 0.09}
# Toy data: share of poor texts with 1, 2 and 3 errors.
ERROR_COUNT_WEIGHTS = {1: 0.77, 2: 0.20, 3: 0.03}

_CLOSING_PUNCT = tuple(",.!?:;)]}%”»")


# --------------------------------------------------------------------------- lexicon

def _features(token: Token, names: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(",".join(token.morph.get(name)) for name in names)


_NOUN_FEATS = ("Number", "Definite", "Case")
_VERB_FEATS = ("VerbForm", "Tense", "Mood", "Voice")
_PARTICIPLE_FEATS = ("Gender", "Number", "Definite")


@dataclass
class Lexicon:
    """Word forms and frequencies observed in the clean corpus.

    spaCy can analyse word forms but cannot generate them, so inflected forms are looked
    up here instead ("modellen" -> lemma "modell" -> the indefinite form seen in the corpus).
    """
    forms: dict = field(default_factory=lambda: defaultdict(lambda: defaultdict(Counter)))
    vocab: Counter = field(default_factory=Counter)
    adjectives: Counter = field(default_factory=Counter)

    def add(self, doc: Doc) -> None:
        for t in doc:
            if not t.is_alpha:
                continue
            word = t.text.lower()
            self.vocab[word] += 1
            if t.pos_ == "ADJ":
                self.adjectives[word] += 1
            if "Part" in t.morph.get("VerbForm"):  # tagged ADJ or VERB: målad, målat, målade
                self.forms[(t.lemma_, "PART")][_features(t, _PARTICIPLE_FEATS)][word] += 1
            elif t.pos_ == "NOUN":
                self.forms[(t.lemma_, "NOUN")][_features(t, _NOUN_FEATS)][word] += 1
            elif t.pos_ in ("VERB", "AUX"):
                self.forms[(t.lemma_, t.pos_)][_features(t, _VERB_FEATS)][word] += 1

    def known(self, word: str, min_count: int = 3) -> bool:
        return self.vocab[word.lower()] >= min_count

    def form(self, lemma: str, pos: str, feats: tuple[str, ...]) -> str | None:
        counts = self.forms.get((lemma, pos), {}).get(feats)
        return counts.most_common(1)[0][0] if counts else None

    def verb_alternatives(self, token: Token) -> list[str]:
        """Forms of the same verb from a *different* verb-form class: finite <-> infinitive <->
        supine (anställde -> anställt, väntar -> vänta). Present <-> past is excluded on purpose:
        a tense change is usually still grammatical ("Jag köper/köpte en jacka")."""
        current = token.text.lower()
        current_form = token.morph.get("VerbForm")[0]
        voice = ",".join(token.morph.get("Voice"))
        alternatives = set()
        for (verb_form, _tense, mood, v), counts in self.forms.get((token.lemma_, token.pos_), {}).items():
            if v != voice or verb_form not in ("Fin", "Inf", "Sup") or mood == "Imp":
                continue
            if verb_form == current_form:
                continue
            form = counts.most_common(1)[0][0]
            if form != current:
                alternatives.add(form)
        return sorted(alternatives)


# --------------------------------------------------------------------------- editing

class Draft:
    """A passage being edited: replacements, deletions and moves of original tokens."""

    def __init__(self, doc: Doc):
        self.doc = doc
        self.texts = [t.text for t in doc]
        self.order = list(range(len(doc)))
        self.touched: set[int] = set()

    def free(self, *indices: int) -> bool:
        return not any(i in self.touched for i in indices)

    def replace(self, i: int, text: str) -> None:
        self.texts[i] = text
        self.touched.add(i)

    def move_before(self, span: range, target: int) -> None:
        """Move the tokens in `span` (contiguous, original indices) to just before `target`."""
        rest = [i for i in self.order if i not in span]
        at = rest.index(target)
        self.order = rest[:at] + list(span) + rest[at:]
        self.touched.update(span)
        self.touched.add(target)

    def render(self) -> str:
        visible = [i for i in self.order if self.texts[i]]
        texts = list(self.texts)
        first = visible[0]
        if first != 0 and self.doc[0].text[:1].isupper():
            # A new word now starts the passage: fix the capitalisation on both ends.
            texts[first] = texts[first][:1].upper() + texts[first][1:]
            if texts[0] and self.doc[0].pos_ != "PROPN" and not self.doc[0].text.isupper():
                texts[0] = texts[0][:1].lower() + texts[0][1:]
        out = texts[first]
        prev = first
        for i in visible[1:]:
            skipped = range(prev + 1, i)
            if i > prev and all(not self.texts[j] for j in skipped):
                sep = self.doc[i - 1].whitespace_  # original spacing (possibly around a deletion)
            else:
                sep = "" if texts[i].startswith(_CLOSING_PUNCT) else " "
            out += sep + texts[i]
            prev = i
        return out.strip()


def _match_case(original: str, new: str) -> str:
    return new[:1].upper() + new[1:] if original[:1].isupper() else new


ErrorRule = Callable[[Draft, Lexicon, random.Random], str | None]


# --------------------------------------------------------------------------- error rules

_GENDER_SWAP = {
    "en": "ett", "ett": "en", "den": "det", "det": "den", "min": "mitt", "mitt": "min",
    "din": "ditt", "ditt": "din", "sin": "sitt", "sitt": "sin", "ingen": "inget", "inget": "ingen",
    "någon": "något", "något": "någon", "vilken": "vilket", "vilket": "vilken",
    "denna": "detta", "detta": "denna", "annan": "annat", "annat": "annan",
}


def wrong_gender(d: Draft, lex: Lexicon, rng: random.Random) -> str | None:
    """en hus / ett bil / den nya huset: determiner with the wrong grammatical gender."""
    cands = [t for t in d.doc if t.text.lower() in _GENDER_SWAP and t.dep_ == "det"
             and t.head.pos_ == "NOUN" and "Sing" in t.head.morph.get("Number") and d.free(t.i)]
    if not cands:
        return None
    t = rng.choice(cands)
    d.replace(t.i, _match_case(t.text, _GENDER_SWAP[t.text.lower()]))
    return "wrong grammatical gender"


def adjective_agreement(d: Draft, lex: Lexicon, rng: random.Random) -> str | None:
    """ett gemensam avtal / de stor husen / huset är stor: adjective not agreeing with its noun."""
    cands = []
    for t in d.doc:
        if t.pos_ != "ADJ" or not t.is_alpha or not d.free(t.i) or "Pos" not in t.morph.get("Degree"):
            continue
        if t.text.lower() != t.lemma_:
            if t.dep_ in ("amod", "ROOT", "xcomp", "acl") and lex.known(t.lemma_):
                cands.append((t, _match_case(t.text, t.lemma_)))  # gemensamt/stora -> gemensam/stor
        elif ("Com" in t.morph.get("Gender") and "Ind" in t.morph.get("Definite")
              and not t.lemma_.endswith(("t", "d"))):
            suffix = "tt" if t.lemma_[-1] in "aeiouyåäö" else "t"
            if lex.known(t.text + suffix):
                cands.append((t, t.text + suffix))  # en stor bil -> en stort bil, en ny -> en nytt
    if not cands:
        return None
    t, new = rng.choice(cands)
    d.replace(t.i, new)
    return "agreement error"


def participle_agreement(d: Draft, lex: Lexicon, rng: random.Random) -> str | None:
    """Huset är målat -> Huset är målad; butiken var stängd -> butiken var stängt; de stängda
    dörrarna -> de stängd dörrarna: past participle not agreeing with its noun."""
    cands = []
    for t in d.doc:
        if not t.is_alpha or not d.free(t.i) or t.dep_ not in ("amod", "ROOT", "xcomp", "acl"):
            continue
        if "Fin" in t.morph.get("VerbForm") or any(c.lemma_ == "ha" for c in t.children):
            continue  # "Han målade huset" is a past tense, "har målat" a supine
        current = t.text.lower()
        participle_forms = lex.forms.get((t.lemma_, "PART"), {})
        # The tagger marks the same word as a participle in one sentence and not in the next,
        # so a word the lexicon has seen as a participle of this lemma also counts.
        own = {feats for feats, counts in participle_forms.items() if current in counts}
        if "Part" in t.morph.get("VerbForm"):
            own.add(_features(t, _PARTICIPLE_FEATS))
        if not own:
            continue
        forms = {form for feats, counts in participle_forms.items()
                 if feats not in own and (form := counts.most_common(1)[0][0]) != current and lex.known(form)}
        if forms:
            cands.append((t, _match_case(t.text, rng.choice(sorted(forms)))))
    if not cands:
        return None
    t, new = rng.choice(cands)
    d.replace(t.i, new)
    return "participle agreement"


# Comparatives whose base form a learner would put after "mer"/"mest" (äldre -> mer gammal).
_IRREGULAR_COMPARISON = {"äldre": "gammal", "äldst": "gammal", "äldsta": "gamla", "större": "stor",
                         "störst": "stor", "största": "stora", "längre": "lång", "yngre": "ung",
                         "högre": "hög", "tyngre": "tung", "mindre": "liten", "bättre": "bra", "bäst": "bra"}
_DEGREE_SUFFIXES = {"Cmp": ("are", "re"), "Sup": ("ast", "aste", "st", "sta")}
_VOWELS = set("aeiouyåäö")


def _one_syllable(word: str) -> bool:
    return sum(1 for a, b in zip(" " + word, word) if b in _VOWELS and a not in _VOWELS) == 1


def periphrastic_comparison(d: Draft, lex: Lexicon, rng: random.Random) -> str | None:
    """kallare -> mer kall, den snabbaste vägen -> den mest snabba vägen, äldre -> mer gammal.

    Only short adjectives and the irregular ones: for long adjectives "mer intressant" is as
    good as "intressantare", so those are left alone.
    """
    cands = []
    for t in d.doc:
        if t.pos_ != "ADJ" or not t.is_alpha or not d.free(t.i):
            continue
        degree, word = t.morph.get("Degree"), t.text.lower()
        if not degree or degree[0] not in ("Cmp", "Sup"):
            continue
        base = _IRREGULAR_COMPARISON.get(word)
        # The word must look like a comparative/superlative of a different base form: the tagger
        # also calls "möss" or "sålt" comparatives, and "främsta"/"yttre" have no base form.
        regular = word.endswith(_DEGREE_SUFFIXES[degree[0]]) and t.lemma_ != word
        if base is None and regular and _one_syllable(t.lemma_) and lex.known(t.lemma_):
            definite_superlative = degree[0] == "Sup" and word.endswith("a")
            base = t.lemma_ + "a" if definite_superlative else t.lemma_  # den snabbaste -> den mest snabba
        if base and lex.known(base):
            adverb = "mer" if degree[0] == "Cmp" else "mest"
            cands.append((t, _match_case(t.text, f"{adverb} {base}")))
    if not cands:
        return None
    t, new = rng.choice(cands)
    d.replace(t.i, new)
    return "periphrastic comparison"


def wrong_definiteness(d: Draft, lex: Lexicon, rng: random.Random) -> str | None:
    """Den svenska modell / en bilen: noun in the wrong definite/indefinite form."""
    cands = []
    for t in d.doc:
        if t.pos_ != "NOUN" or not d.free(t.i) or not t.is_alpha:
            continue
        number, definite, case = _features(t, _NOUN_FEATS)
        flipped = {"Def": "Ind", "Ind": "Def"}.get(definite)
        if not flipped:
            continue
        has_article = any(c.dep_ == "det" for c in t.children)
        if definite == "Ind" and not has_article:
            continue  # bare indefinites ("Jag dricker kaffe") have many grammatical readings
        new = lex.form(t.lemma_, "NOUN", (number, flipped, case))
        if new is None and definite == "Def" and number == "Sing":
            new = t.lemma_
        if new and new != t.text.lower() and lex.known(new):
            cands.append((t, _match_case(t.text, new)))
    if not cands:
        return None
    t, new = rng.choice(cands)
    d.replace(t.i, new)
    return "wrong definite/indefinite form"


_AUXILIARY = ("aux", "aux:pass", "cop")


def _in_subordinate_clause(verb: Token) -> bool:
    clause_head = verb.head if verb.dep_ in _AUXILIARY else verb
    return clause_head.dep_ in _SUBORDINATE or any(c.dep_ == "mark" for c in clause_head.children)


def wrong_verb_form(d: Draft, lex: Lexicon, rng: random.Random) -> str | None:
    """har gick / han äta / anställde -> anställt: a different form of the same verb."""
    cands = [t for t in d.doc if t.pos_ in ("VERB", "AUX") and d.free(t.i) and t.is_alpha
             and t.morph.get("VerbForm") and t.morph.get("VerbForm")[0] in ("Fin", "Inf", "Sup")
             and "Imp" not in t.morph.get("Mood")]
    rng.shuffle(cands)
    for t in cands:
        alternatives = [a for a in lex.verb_alternatives(t) if lex.known(a)]
        if _in_subordinate_clause(t):
            # Swedish may drop "har" in subordinate clauses ("eftersom han kommit"), so a
            # supine there can be grammatical: only offer finite <-> infinitive swaps.
            supines = {f for (vf, *_), c in lex.forms.get((t.lemma_, t.pos_), {}).items()
                       if vf == "Sup" for f in c}
            alternatives = [a for a in alternatives if a not in supines]
        if alternatives:
            d.replace(t.i, _match_case(t.text, rng.choice(alternatives)))
            return "wrong verb form"
    return None


# Common strong and irregular verbs: infinitive -> (past forms, supine). Learners and children
# inflect these as if they were regular: sprang -> "springde", sa -> "sägde", gick -> "gådde",
# skrivit -> "skrivt". The table is matched on word forms, because spaCy's lemmas for
# irregular verbs are unreliable (it misses "sprang", "åt", "skrivit").
_IRREGULAR_VERBS = {
    "binda": ("band", "bundit"), "bita": ("bet", "bitit"), "bjuda": ("bjöd", "bjudit"),
    "bli": ("blev", "blivit"), "bryta": ("bröt", "brutit"), "bära": ("bar", "burit"),
    "dra": ("drog", "dragit"), "dricka": ("drack", "druckit"), "driva": ("drev", "drivit"),
    "dö": ("dog", "dött"), "falla": ("föll", "fallit"), "fara": ("for", "farit"),
    "finna": ("fann", "funnit"), "flyga": ("flög", "flugit"), "flyta": ("flöt", "flutit"),
    "frysa": ("frös", "frusit"), "få": ("fick", "fått"), "ge": ("gav", "gett"),
    "gripa": ("grep", "gripit"), "gråta": ("grät", "gråtit"), "gå": ("gick", "gått"),
    "göra": ("gjorde", "gjort"), "hinna": ("hann", "hunnit"), "hålla": ("höll", "hållit"),
    "komma": ("kom", "kommit"), "le": ("log", "lett"), "ligga": ("låg", "legat"),
    "ljuga": ("ljög", "ljugit"), "låta": ("lät", "låtit"), "lägga": ("lade la", "lagt"),
    "njuta": ("njöt", "njutit"), "rida": ("red", "ridit"), "se": ("såg", "sett"),
    "sitta": ("satt", "suttit"), "sjunga": ("sjöng", "sjungit"), "sjunka": ("sjönk", "sjunkit"),
    "skina": ("sken", "skinit"), "skjuta": ("sköt", "skjutit"), "skrika": ("skrek", "skrikit"),
    "skriva": ("skrev", "skrivit"), "slå": ("slog", "slagit"), "sova": ("sov", "sovit"),
    "springa": ("sprang", "sprungit"), "stiga": ("steg", "stigit"), "stjäla": ("stal", "stulit"),
    "stå": ("stod", "stått"), "sälja": ("sålde", "sålt"), "säga": ("sa sade", "sagt"),
    "sätta": ("satte", "satt"), "ta": ("tog", "tagit"), "vinna": ("vann", "vunnit"),
    "vrida": ("vred", "vridit"), "välja": ("valde", "valt"), "äta": ("åt", "ätit"),
}
_PAST_TO_INFINITIVE = {p: inf for inf, (pasts, _) in _IRREGULAR_VERBS.items() for p in pasts.split()}
# Forms that are also common nouns, prepositions or adjectives (åt, steg, drog, låg, ...):
# only changed when the tagger says they are verbs. Other forms (sprang, gick, skrev) are
# unambiguous, so the tagger's frequent mistakes on them ("sprang" as a noun) do not matter.
_AMBIGUOUS_FORMS = {"åt", "bar", "band", "steg", "drog", "låg", "red", "sov", "satt", "sken",
                    "for", "log", "lät", "la", "kom", "bet", "stal"}
_SUPINE_TO_INFINITIVE = {sup: inf for inf, (_, sup) in _IRREGULAR_VERBS.items()}
_VOICELESS = tuple("ptkxs")


def _regularized(lemma: str, verb_form: str) -> str | None:
    """The form a regular verb would have: springa -> springde / springt, ta -> tade."""
    if len(lemma) <= 3 and lemma.endswith("a"):  # ta, dra: like 1st conjugation
        return lemma + ("de" if verb_form == "Past" else "t")
    stem = lemma[:-1] if lemma.endswith("a") else lemma
    vowel_stem = not lemma.endswith("a")  # gå, se, dö, få, ...
    if verb_form == "Past":
        if vowel_stem:
            return stem + "dde"  # gådde, sedde
        if stem.endswith("t"):
            return stem + ("e" if stem.endswith("tt") else "te")  # ätte, sitte
        return stem + ("te" if stem.endswith(_VOICELESS) else "de")  # springde, sägde, görde
    if verb_form == "Sup" and not vowel_stem and not stem.endswith("t"):
        return stem + "t"  # skrivt, drickt
    return None


def regularized_verb(d: Draft, lex: Lexicon, rng: random.Random) -> str | None:
    """sprang -> springde, sa -> sägde, har skrivit -> har skrivt: regular ending on an irregular verb.

    These forms are deliberately non-words: unlike accidental non-words from tagging mistakes,
    they are errors people actually make.
    """
    cands = []
    for t in d.doc:
        word = t.text.lower()
        if not d.free(t.i) or t.pos_ == "PROPN":
            continue
        if word in _AMBIGUOUS_FORMS and t.pos_ not in ("VERB", "AUX"):
            continue
        # "satt" is both past of sitta and supine of sätta: the tagger decides which.
        if word in _PAST_TO_INFINITIVE and "Sup" not in t.morph.get("VerbForm"):
            new = _regularized(_PAST_TO_INFINITIVE[word], "Past")
        elif word in _SUPINE_TO_INFINITIVE:
            new = _regularized(_SUPINE_TO_INFINITIVE[word], "Sup")
        else:
            continue
        if new and new != t.text.lower() and not lex.known(new, min_count=1):
            cands.append((t, _match_case(t.text, new)))
    if not cands:
        return None
    t, new = rng.choice(cands)
    d.replace(t.i, new)
    return "over-regularised verb form"


# "Tack" -> "Tacka" is itself an imperative; "Var" (where) -> "Vara" is not an imperative error.
_NOT_IMPERATIVE_POS = {"NOUN", "PRON", "DET", "ADP", "SCONJ", "CCONJ", "PROPN", "NUM", "INTJ"}
_NOT_IMPERATIVE_WORDS = {"var"}


def infinitive_for_imperative(d: Draft, lex: Lexicon, rng: random.Random) -> str | None:
    """Ring mig! -> Ringa mig!; Värm ugnen -> Värma ugnen: infinitive used as an imperative.

    spaCy often misses sentence-initial imperatives (it tags "Värm" as an infinitive and
    "Stäng" as an adverb), so a sentence-initial word also counts when word + "a" is a known
    infinitive and the word has no subject of its own ("Bor du här?" is a question).
    """
    cands = []
    for t in d.doc:
        word = t.text.lower()
        if (not t.is_alpha or word.endswith("a") or word in _NOT_IMPERATIVE_WORDS or not d.free(t.i)
                or t.pos_ in _NOT_IMPERATIVE_POS):
            continue
        if any(c.dep_.startswith("nsubj") for c in t.children):
            continue
        infinitive = word + "a"
        tagged = "Imp" in t.morph.get("Mood")
        known_infinitive = any(feats[0] == "Inf" and infinitive in counts
                               for feats, counts in lex.forms.get((infinitive, "VERB"), {}).items())
        if known_infinitive and (tagged or t.i == t.sent.start):
            cands.append((t, _match_case(t.text, infinitive)))
    if not cands:
        return None
    t, new = rng.choice(cands)
    d.replace(t.i, new)
    return "infinitive instead of imperative"


def v2_violation(d: Draft, lex: Lexicon, rng: random.Random) -> str | None:
    """Igår gick jag -> Igår jag gick; Hur mår du? -> Hur du mår?; Idag är det kallt -> Idag det
    är kallt: verb-second order broken."""
    cands = []
    for root in d.doc:
        if root.dep_ != "ROOT":
            continue
        # The finite verb is the root itself, or its auxiliary/copula ("har ätit", "är kallt").
        v = root if "Fin" in root.morph.get("VerbForm") else next(
            (c for c in root.children if c.dep_ in _AUXILIARY and "Fin" in c.morph.get("VerbForm")), None)
        if v is None or v.i == v.sent.start:
            continue
        subjects = [c for c in root.children if c.dep_.startswith("nsubj") and c.i > v.i]
        if not subjects:
            continue
        s = subjects[0]
        span = range(s.left_edge.i, s.right_edge.i + 1)
        if span.start > v.i and d.free(v.i, *span):
            cands.append((v, span))
    if not cands:
        return None
    v, span = rng.choice(cands)
    d.move_before(span, v.i)
    return "verb-second word order violated"


# Clause adverbs: in a main clause they follow the finite verb ("Han kom inte", not "Han inte
# kom"). In a subordinate clause they precede it ("att han inte kom"), but only some sound wrong
# after it: "att han kom också/ofta/bara" is fine, "att han kom inte/aldrig" is not. "bara" and
# "kanske" may precede the verb even in main clauses ("Han bara gick", "Han kanske kommer").
_MAIN_CLAUSE_ADVERBS = {"inte", "aldrig", "alltid", "ofta", "sällan", "redan", "också", "ju", "nog",
                        "fortfarande", "verkligen", "egentligen", "faktiskt", "förmodligen", "troligen",
                        "knappast"}
_SUBORDINATE_ADVERBS = {"inte", "aldrig", "ju", "knappast", "fortfarande", "verkligen", "egentligen",
                        "förmodligen", "troligen"}
_MOVABLE_ADVERBS = _MAIN_CLAUSE_ADVERBS | {"bara", "kanske"}
_SUBORDINATE = {"ccomp", "advcl", "acl", "acl:relcl", "csubj"}


def adverb_placement(d: Draft, lex: Lexicon, rng: random.Random) -> str | None:
    """att han inte kom -> att han kom inte; Han kom inte -> Han inte kom; Jag kan inte komma ->
    Jag inte kan komma; Han är inte sjuk -> Han inte är sjuk."""
    cands = []
    for a in d.doc:
        word = a.text.lower()
        if word not in _MAIN_CLAUSE_ADVERBS or not d.free(a.i):
            continue
        clause = a.head
        # The finite verb is the clause head itself, or its auxiliary/copula ("kan komma", "är sjuk").
        finite = clause if "Fin" in clause.morph.get("VerbForm") else next(
            (c for c in clause.children if c.dep_ in _AUXILIARY and "Fin" in c.morph.get("VerbForm")), None)
        if finite is None or not d.free(finite.i):
            continue
        subordinate = clause.dep_ in _SUBORDINATE or any(c.dep_ == "mark" for c in clause.children)
        if subordinate and word in _SUBORDINATE_ADVERBS and a.i == finite.i - 1:
            cands.append((range(finite.i, finite.i + 1), a.i))  # verb jumps in front of the adverb
        elif clause.dep_ == "ROOT" and a.i == finite.i + 1 and any(
                c.dep_.startswith("nsubj") and c.i < finite.i for c in clause.children):
            cands.append((range(a.i, a.i + 1), finite.i))  # adverb jumps in front of the verb
    if not cands:
        return None
    span, target = rng.choice(cands)
    d.move_before(span, target)
    return "adverb/negation placement"


_WH_WORDS = {"vad", "vem", "vems", "vilken", "vilket", "vilka", "var", "vart", "varför", "hur", "när", "varifrån"}


def subordinate_inversion(d: Draft, lex: Lexicon, rng: random.Random) -> str | None:
    """vad han heter -> vad heter han; om du kan komma -> om kan du komma; varför hon alltid
    kommer -> varför kommer hon alltid: main-clause (inverted) order in a subordinate clause."""
    cands = []
    for v in d.doc:
        if (v.pos_ not in ("VERB", "AUX") or "Fin" not in v.morph.get("VerbForm")
                or not _in_subordinate_clause(v) or not d.free(v.i)):
            continue
        clause = v.head if v.dep_ in ("aux", "aux:pass", "cop") else v
        subjects = [c for c in clause.children if c.dep_.startswith("nsubj") and c.i < v.i]
        if not subjects:
            continue
        span = range(subjects[-1].left_edge.i, subjects[-1].right_edge.i + 1)
        if any(t.text.lower() not in _MOVABLE_ADVERBS for t in d.doc[span.stop:v.i]):
            continue  # only "subject (adverb) verb" is turned into "verb subject (adverb)"
        introducers = d.doc[clause.left_edge.i:span.start]  # empty when "som" is the subject
        if d.free(*span) and any(t.dep_ == "mark" or t.text.lower() in _WH_WORDS | {"som"} for t in introducers):
            cands.append((v, span))
    if not cands:
        return None
    v, span = rng.choice(cands)
    d.move_before(range(v.i, v.i + 1), span.start)
    return "word order in subordinate clause"


_NOT_COMPOUND_PARTS = {  # prefixes and particles: "för handlingar" is not a split compound
    "för", "med", "till", "över", "under", "upp", "uppe", "från", "efter", "inne", "utan",
    "mot", "genom", "bort", "fram", "ihop", "samman", "sam", "ut", "in", "an", "be",
    "ge", "miss", "o", "van", "huvud", "mellan", "inom", "utom", "omkring",
}


def split_compound(d: Draft, lex: Lexicon, rng: random.Random) -> str | None:
    """vinterjacka -> vinter jacka; arbetsmarknadsparterna -> arbetsmarknads parterna."""
    cands = []
    for t in d.doc:
        word = t.text
        if t.pos_ not in ("NOUN", "ADJ") or not t.is_alpha or len(word) < 8 or not d.free(t.i):
            continue
        for k in range(3, len(word) - 2):
            left, right = word[:k], word[k:]
            if left.lower() in _NOT_COMPOUND_PARTS or left.lower().rstrip("s") in _NOT_COMPOUND_PARTS:
                continue
            if lex.adjectives[left.lower()] >= 3:
                continue  # storstad -> "stor stad" is a valid adjective + noun phrase
            left_ok = lex.known(left) or (left.endswith("s") and lex.known(left[:-1]))
            # A short or rare right part is often a fragment or foreign word ("använd are").
            if left_ok and len(right) >= 4 and lex.known(right, min_count=5):
                cands.append((t, f"{left} {right}"))
    if not cands:
        return None
    t, new = rng.choice(cands)
    d.replace(t.i, new)
    return "compound written as two words"


def wrong_plural(d: Draft, lex: Lexicon, rng: random.Random) -> str | None:
    """medarbetare -> medarbetarer; flickor -> flickar: wrong plural ending."""
    cands = []
    for t in d.doc:
        if (t.pos_ != "NOUN" or "Plur" not in t.morph.get("Number") or not t.is_alpha
                or t.dep_ == "ROOT" or not d.free(t.i)):  # ROOT "nouns" are mostly mis-tagged verbs
            continue
        word = t.text.lower()
        definite_suffix = "na" if word.endswith(("orna", "arna", "erna")) else ""
        base = word[:-2] if definite_suffix else word
        if base.endswith(("or", "ar", "er")):
            stem, options = base[:-2], ("or", "ar", "er")
            new_forms = [stem + e + definite_suffix for e in options if not base.endswith(e)]
        elif word == t.lemma_:  # zero plural: ett år - flera år, en medarbetare - flera medarbetare
            new_forms = [word + ("r" if word.endswith("e") else "er")]
        else:
            continue
        new_forms = [f for f in new_forms if not lex.known(f, min_count=1)]  # must not be a real word
        if new_forms:
            cands.append((t, _match_case(t.text, rng.choice(new_forms))))
    if not cands:
        return None
    t, new = rng.choice(cands)
    d.replace(t.i, new)
    return "wrong plural form"


_SUBJECT_TO_OBJECT = {"jag": "mig", "du": "dig", "han": "honom", "hon": "henne", "vi": "oss", "de": "dem"}
_OBJECT_TO_SUBJECT = {v: k for k, v in _SUBJECT_TO_OBJECT.items()}


def wrong_pronoun(d: Draft, lex: Lexicon, rng: random.Random) -> str | None:
    """Mig och min syster ska åka / jag såg de / De tog deras bilar (instead of sina)."""
    cands = []
    for t in d.doc:
        word = t.text.lower()
        if t.pos_ != "PRON" or not d.free(t.i):
            continue
        if word in _SUBJECT_TO_OBJECT and t.dep_.startswith("nsubj"):
            cands.append((t, _SUBJECT_TO_OBJECT[word]))
        elif word in _OBJECT_TO_SUBJECT and t.dep_ in ("obj", "iobj", "obl"):
            cands.append((t, _OBJECT_TO_SUBJECT[word]))
        elif word in ("sin", "sitt", "sina"):
            subject = next((c for c in t.head.head.children if c.dep_.startswith("nsubj")), None)
            if subject is not None and "Plur" in subject.morph.get("Number"):
                cands.append((t, "deras"))  # reflexive possessive with a plural subject
    if not cands:
        return None
    t, new = rng.choice(cands)
    d.replace(t.i, _match_case(t.text, new))
    return "wrong pronoun form"


# Words that govern one fixed preposition, with typical learner substitutions. A free swap
# ("i tjugo minuter" -> "på tjugo minuter") is too often still grammatical, so swaps are
# limited to these governed prepositions plus "i" before place names ("bor på Sverige").
# Substitutes must be wrong in every reading, which rules out particle verbs and other
# senses: tänka om/över, tro om, lita till, titta till/mot, lyssna till, svara för, handla på
# (shop at), prata på, berätta för (tell someone), vänta till (wait until), längta till,
# rädd om, beroende på, bero av, jämföra mot, bidra med, söka på/av, lyssna av, leta på,
# gifta sig på, fokusera om, be för (pray for), trött av, satsa i, känd av; "arbeta med" and
# "prata om" have no safe substitute (arbeta på/för/av, prata på/för/av sig). "intressera sig för"
# is correct, so only the adjective "intresserad av" is included.
_GOVERNED_PREPOSITIONS = {
    ("vänta", "på"): ("för", "av"), ("tänka", "på"): ("för", "av"), ("tro", "på"): ("i", "för"),
    ("lita", "på"): ("i", "för"), ("titta", "på"): ("för", "av"), ("lyssna", "på"): ("för",),
    ("svara", "på"): ("till", "av"), ("bero", "på"): ("om", "till"), ("handla", "om"): ("av",),
    ("berätta", "om"): ("på", "av"), ("drömma", "om"): ("på", "av"),
    ("tycka", "om"): ("på", "för"), ("fråga", "om"): ("på", "av"), ("tacka", "för"): ("på", "om"),
    ("delta", "i"): ("på", "till"), ("intresserad", "av"): ("för", "i"), ("rädd", "för"): ("av", "på"),
    ("beroende", "av"): ("från", "till"), ("ansvara", "för"): ("om", "på"), ("bestå", "av"): ("från", "med"),
    ("jämföra", "med"): ("till", "av"), ("gifta", "med"): ("till",),
    ("leda", "till"): ("för", "på"), ("bidra", "till"): ("för", "på"), ("sträva", "efter"): ("på", "till"),
    ("söka", "efter"): ("för",), ("ansöka", "om"): ("för", "på"), ("be", "om"): ("på", "efter"),
    ("fundera", "på"): ("för", "till"), ("stolt", "över"): ("på", "av"), ("nöjd", "med"): ("av", "på"),
    ("trött", "på"): ("med", "för"), ("kär", "i"): ("på", "med"), ("längta", "efter"): ("för", "på"),
    ("leta", "efter"): ("för", "till"), ("ont", "i"): ("på",), ("skyldig", "till"): ("av", "på"),
    ("fokusera", "på"): ("till", "över"), ("koncentrera", "på"): ("till", "över"),
    ("satsa", "på"): ("för", "till"), ("känd", "för"): ("om", "på"),
}


def wrong_preposition(d: Draft, lex: Lexicon, rng: random.Random) -> str | None:
    """vänta på -> vänta för; i Sverige -> på Sverige."""
    cands = []
    for t in d.doc:
        if t.pos_ != "ADP" or t.dep_ != "case" or not d.free(t.i):
            continue
        prep, noun = t.text.lower(), t.head
        governor = noun.head.lemma_.lower()
        if (governor, prep) in _GOVERNED_PREPOSITIONS:
            cands.append((t, rng.choice(_GOVERNED_PREPOSITIONS[(governor, prep)])))
        elif prep == "i" and noun.pos_ == "PROPN" and not noun.text.isupper():  # "på SCF" (an organisation) is fine
            cands.append((t, "på"))
    if not cands:
        return None
    t, new = rng.choice(cands)
    d.replace(t.i, _match_case(t.text, new))
    return "wrong or missing preposition"


def missing_subject(d: Draft, lex: Lexicon, rng: random.Random) -> str | None:
    """Det snöar ute nu -> Snöar ute nu; Igår gick jag -> Igår gick: dropped subject.

    A sentence-initial personal pronoun is not dropped: "Köpte en ny jacka." is acceptable
    informal (diary-style) Swedish. Expletive "det" and inverted subjects cannot be dropped.
    """
    def droppable(t: Token) -> bool:
        if t.i == t.sent.start:
            return t.text.lower() == "det"
        return t.i == t.head.i + 1 and t.text.lower() in ("det", "jag", "vi", "han", "hon", "de", "du")

    cands = [t for t in d.doc if t.pos_ == "PRON" and t.dep_ in ("nsubj", "expl") and d.free(t.i)
             and t.head.dep_ == "ROOT" and droppable(t)]
    if not cands:
        return None
    t = rng.choice(cands)
    d.replace(t.i, "")
    return "missing subject"


_MODALS = {"kan", "ska", "skall", "vill", "måste", "bör", "får", "kunde", "skulle", "ville", "borde"}


def superfluous_att(d: Draft, lex: Lexicon, rng: random.Random) -> str | None:
    """Jag kan simma -> Jag kan att simma: infinitive marker after a modal verb."""
    cands = [t.head for t in d.doc if t.text.lower() in _MODALS and t.dep_ == "aux"
             and "Inf" in t.head.morph.get("VerbForm") and t.head.i > t.i and d.free(t.head.i)
             and not any(c.text.lower() == "att" for c in t.head.children)]
    if not cands:
        return None
    v = rng.choice(cands)
    d.replace(v.i, "att " + v.text)
    return "superfluous word"


# Target: how often each error type occurs among the toy data's poor examples (its "wrong verb
# form" errors are split between ordinary form swaps and over-regularised strong verbs, and its
# agreement errors between adjectives, participles and comparatives).
ERROR_TARGETS: dict[ErrorRule, float] = {
    wrong_verb_form: 30, regularized_verb: 10, adjective_agreement: 29, participle_agreement: 8,
    periphrastic_comparison: 5, wrong_definiteness: 31, v2_violation: 31, wrong_gender: 27,
    adverb_placement: 18, subordinate_inversion: 4, wrong_pronoun: 17, wrong_preposition: 17,
    split_compound: 15, wrong_plural: 9, missing_subject: 5, superfluous_att: 4,
    infinitive_for_imperative: 3,
}
# Sampling weights, calibrated with scripts/calibrate_error_weights.py so that the error mix of
# the final training set (after length resampling) matches ERROR_TARGETS. Rules that rarely
# find a place need large weights: a V2 violation needs an inverted subject, which few
# (especially short) sentences have. V2 and adverb placement stay ~1 point below target even
# at the top weight, because they are already chosen wherever they apply.
ERROR_RULES: dict[ErrorRule, float] = {
    wrong_verb_form: 0.625, regularized_verb: 8.67, adjective_agreement: 4.93, participle_agreement: 7.21,
    periphrastic_comparison: 12.2, wrong_definiteness: 2.16, v2_violation: 31.6, wrong_gender: 5.55,
    adverb_placement: 100, subordinate_inversion: 0.942, wrong_pronoun: 1.26, wrong_preposition: 32.9,
    split_compound: 0.948, wrong_plural: 0.282, missing_subject: 2.74, superfluous_att: 0.898,
    infinitive_for_imperative: 6.65,
}


def inject_errors(doc: Doc, lexicon: Lexicon, rng: random.Random, n_errors: int,
                  rules: dict[ErrorRule, float] | None = None) -> tuple[str, list[str]] | None:
    """Introduce up to n_errors errors of different types. Returns (text, error descriptions),
    or None if no error rule applies to this passage. `rules` maps rules to sampling weights
    (default ERROR_RULES)."""
    draft = Draft(doc)
    remaining = dict(ERROR_RULES if rules is None else rules)
    errors: list[str] = []
    while remaining and len(errors) < n_errors:
        fn = rng.choices(list(remaining), weights=list(remaining.values()))[0]
        del remaining[fn]
        if (description := fn(draft, lexicon, rng)) is not None:
            errors.append(description)
    if not errors:
        return None
    text = draft.render()
    return (text, errors) if text != doc.text.strip() else None
