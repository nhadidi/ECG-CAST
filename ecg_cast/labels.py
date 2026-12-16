"""ECG-CAST's rule-based labels from MIMIC-IV-ECG machine interpretations."""

from dataclasses import dataclass
from functools import lru_cache
import re
import unicodedata

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Finding:
    name: str
    pattern: str
    family: str
    exclude: str | None = None
    differential_pattern: str | None = None
    unresolved_pattern: str | None = None
    role: str = "current_finding"


# The order below is the candidate order. Preserve it when filtering training classes.
FINDINGS = (
    Finding(
        "sinus_rhythm",
        r"\b(?:normal )?sinus rhythm\b",
        "rhythm",
        differential_pattern=r"\bsinus(?: rhythm)? or ectopic atrial rhythm\b",
        unresolved_pattern=r"\bregular supraventricular rhythm\b",
    ),
    Finding(
        "sinus_bradycardia",
        r"\bsinus bradycardia\b",
        "rhythm",
        differential_pattern=r"\bsinus(?: bradycardia)? or ectopic atrial bradycardia\b",
        unresolved_pattern=r"\bregular supraventricular rhythm\b",
    ),
    Finding(
        "sinus_tachycardia",
        r"\bsinus tachycardia\b",
        "rhythm",
        differential_pattern=r"\bsinus(?: tachycardia)? or ectopic atrial tachycardia\b|\bsinus \(\?\s*atrial\) tachycardia\b",
        unresolved_pattern=r"\bregular supraventricular rhythm\b",
    ),
    Finding(
        "sinus_arrhythmia",
        r"\bsinus arrhythmia\b",
        "rhythm",
    ),
    Finding(
        "sinus_pause",
        r"\bsinus (?:pause|arrest)\b",
        "rhythm",
    ),
    Finding(
        "atrial_fibrillation",
        r"\b(?:atrial fib(?:rillation)?|afib)\b",
        "rhythm",
    ),
    Finding(
        "atrial_flutter",
        r"\batrial flut(?:ter)?\b",
        "rhythm",
        unresolved_pattern=r"\bregular supraventricular rhythm\b",
    ),
    Finding(
        "atrial_tachycardia",
        r"\batrial tachycardia\b",
        "rhythm",
        differential_pattern=r"\bsinus(?: tachycardia)? or ectopic atrial tachycardia\b|\bsinus \(\?\s*atrial\) tachycardia\b",
        unresolved_pattern=r"\bregular supraventricular rhythm\b",
    ),
    Finding(
        "multifocal_atrial_tachycardia",
        r"\bmultifocal atrial tachycardia\b",
        "rhythm",
    ),
    Finding(
        "ectopic_atrial_rhythm",
        r"\b(?:ectopic|low|unusual) atrial rhythm\b|\bectopic atrial bradycardia\b",
        "rhythm",
        differential_pattern=r"\bsinus(?: rhythm)? or ectopic atrial rhythm\b|\bsinus(?: bradycardia)? or ectopic atrial bradycardia\b",
        unresolved_pattern=r"\bregular supraventricular rhythm\b",
    ),
    Finding(
        "junctional_rhythm",
        r"\bjunctional rhythm\b",
        "rhythm",
        unresolved_pattern=r"\bregular supraventricular rhythm\b",
    ),
    Finding(
        "junctional_bradycardia",
        r"\bjunctional bradycardia\b",
        "rhythm",
        unresolved_pattern=r"\bregular supraventricular rhythm\b",
    ),
    Finding(
        "junctional_tachycardia",
        r"\bjunctional tachycardia\b",
        "rhythm",
        unresolved_pattern=r"\bregular supraventricular rhythm\b",
    ),
    Finding(
        "accelerated_junctional_rhythm",
        r"\baccelerated junctional\b",
        "rhythm",
        unresolved_pattern=r"\bregular supraventricular rhythm\b",
    ),
    Finding(
        "supraventricular_tachycardia",
        r"\b(?:supraventricular tachycardia|svt)\b",
        "rhythm",
        unresolved_pattern=r"\bregular supraventricular rhythm\b",
    ),
    Finding(
        "ventricular_tachycardia",
        r"\bventricular tachycardia\b",
        "rhythm",
    ),
    Finding(
        "ventricular_fibrillation",
        r"\bventricular fibrillation\b",
        "rhythm",
    ),
    Finding(
        "wide_qrs_rhythm",
        r"\bwide[ -]qrs rhythm\b",
        "rhythm",
    ),
    Finding(
        "wide_qrs_tachycardia",
        r"\bwide[ -]qrs tachycardia\b|\bwide[ -]complex tachycardia\b|\btachycardia with (?:a )?wide complex\b",
        "rhythm",
    ),
    Finding(
        "idioventricular_rhythm",
        r"\bidioventricular rhythm\b",
        "rhythm",
    ),
    Finding(
        "accelerated_idioventricular_rhythm",
        r"\baccelerated idioventricular rhythm\b",
        "rhythm",
    ),
    Finding(
        "ventricular_escape",
        r"\bventricular escape\b",
        "rhythm",
    ),
    Finding(
        "junctional_escape",
        r"\bjunctional escape\b",
        "rhythm",
    ),
    Finding(
        "rapid_ventricular_response",
        r"\brapid ventricular response\b|\brvr\b",
        "rhythm",
    ),
    Finding(
        "slow_ventricular_response",
        r"\bslow ventricular response\b",
        "rhythm",
    ),
    Finding(
        "premature_ventricular_complexes",
        r"\bpvcs?\b|\bpvc\(s\)|\bventricular premature complex|\bpremature ventricular (?:complex|contraction)|\bmultiple premature complexes, (?:vent & supraven)\b",
        "rhythm",
    ),
    Finding(
        "premature_atrial_complexes",
        r"\bpacs?\b|\bpac\(s\)|\batrial premature complex|\bpremature atrial (?:complex|contraction)",
        "rhythm",
    ),
    Finding(
        "premature_supraventricular_complexes",
        r"\bpremature supraventricular complex|\bsupraventricular (?:premature|extrasystol)|\bmultiple premature complexes, (?:vent & supraven)\b",
        "rhythm",
    ),
    Finding(
        "fusion_complexes",
        r"\bfusion complex",
        "rhythm",
    ),
    Finding(
        "ventricular_bigeminy",
        r"\bventricular bigeminy|\bbigeminal pvc",
        "rhythm",
    ),
    Finding(
        "ventricular_trigeminy",
        r"\bventricular trigeminy|\btrigeminal pvc",
        "rhythm",
    ),
    Finding(
        "ventricular_couplets",
        r"\bventricular couplet|\bpaired ventricular premature",
        "rhythm",
    ),
    Finding(
        "multiform_ventricular_ectopy",
        r"\b(?:multiform|multifocal) ventricular (?:premature|ectop)",
        "rhythm",
    ),
    Finding(
        "supraventricular_bigeminy",
        r"\bsupraventricular bigeminy",
        "rhythm",
    ),
    Finding(
        "first_degree_av_block",
        r"\b(?:1st|first|1) degree (?:a-v|av|atrioventricular) block\b",
        "conduction",
    ),
    Finding(
        "second_degree_av_block",
        r"\b(?:2nd|second|2) degree (?:a-v|av|atrioventricular) block\b",
        "conduction",
    ),
    Finding(
        "mobitz_i_av_block",
        r"\bmobitz (?:i|1)\b|\bwenckebach\b",
        "conduction",
        exclude=r"\bs[ -]?a block\b|\bsino[ -]?atrial\b[^,;]*\bblock\b",
    ),
    Finding(
        "mobitz_ii_av_block",
        r"\bmobitz (?:ii|2)\b",
        "conduction",
        exclude=r"\bs[ -]?a block\b|\bsino[ -]?atrial\b[^,;]*\bblock\b",
    ),
    Finding(
        "complete_av_block",
        r"\bcomplete (?:heart|av|a-v|atrioventricular) block\b|\b(?:third|3rd) degree (?:a-v|av|atrioventricular) block\b|\b(?:av|a-v|atrioventricular) block, complete\b",
        "conduction",
    ),
    Finding(
        "av_dissociation",
        r"\b(?:a-v|av|atrioventricular) dissociation\b",
        "conduction",
    ),
    Finding(
        "prolonged_pr",
        r"\bprolonged (?:pr|av|a-v) (?:interval|conduction)\b|\blong pr interval\b",
        "conduction",
    ),
    Finding(
        "short_pr",
        r"\bshort pr(?: interval)?\b",
        "conduction",
    ),
    Finding(
        "bifascicular_block",
        r"\bbifascicular block\b",
        "conduction",
    ),
    Finding(
        "intraventricular_conduction_delay",
        r"\b(?:nonspecific )?intraventricular (?:conduction delay|block)\b|\bivcd\b|\biv conduction defect\b|\bintraventricular conduction defect\b|\bi\.v\. conduction defect\b",
        "conduction",
    ),
    Finding(
        "preexcitation",
        r"\bwolff[ -]parkinson[ -]white\b|\bwpw\b|\bpre[ -]?excitation\b",
        "conduction",
    ),
    Finding(
        "right_bundle_branch_block_unspecified_or_complete",
        r"\bright bundle branch block\b|\brbbb\b",
        "conduction",
        exclude=r"\bincomplete\b",
    ),
    Finding(
        "incomplete_right_bundle_branch_block",
        r"\bincomplete (?:right bundle branch block|rbbb)\b",
        "conduction",
    ),
    Finding(
        "left_bundle_branch_block_unspecified_or_complete",
        r"\bleft bundle branch block\b|\blbbb\b",
        "conduction",
        exclude=r"\bincomplete\b",
    ),
    Finding(
        "incomplete_left_bundle_branch_block",
        r"\bincomplete (?:left bundle branch block|lbbb)\b",
        "conduction",
    ),
    Finding(
        "left_anterior_fascicular_block",
        r"\bleft anterior (?:fascicular|hemifascicular) block\b|\blafb\b",
        "conduction",
    ),
    Finding(
        "left_posterior_fascicular_block",
        r"\bleft posterior (?:fascicular|hemifascicular) block\b|\blpfb\b",
        "conduction",
    ),
    Finding(
        "left_ventricular_hypertrophy",
        r"\bleft ventricular hypertrophy\b|\blvh\b",
        "chamber_voltage",
    ),
    Finding(
        "right_ventricular_hypertrophy",
        r"\bright ventricular hypertrophy\b|\brvh\b",
        "chamber_voltage",
    ),
    Finding(
        "biventricular_hypertrophy",
        r"\bbiventricular hypertrophy\b",
        "chamber_voltage",
    ),
    Finding(
        "left_atrial_enlargement",
        r"\bleft atrial (?:enlargement|abnormality|hypertrophy)\b|\blae\b",
        "chamber_voltage",
    ),
    Finding(
        "right_atrial_enlargement",
        r"\bright atrial (?:enlargement|abnormality|hypertrophy)\b|\brae\b",
        "chamber_voltage",
    ),
    Finding(
        "biatrial_enlargement",
        r"\bbiatrial enlargement\b",
        "chamber_voltage",
    ),
    Finding(
        "left_axis_deviation",
        r"\bleft axis deviation\b|\bleftward axis\b|(?<!acute \()\blad\b",
        "morphology",
        unresolved_pattern=r"\bindeterminate (?:frontal qrs |qrs )?axis\b",
    ),
    Finding(
        "right_axis_deviation",
        r"\bright axis deviation\b|\brightward axis\b",
        "morphology",
        unresolved_pattern=r"\bindeterminate (?:frontal qrs |qrs )?axis\b",
    ),
    Finding(
        "extreme_axis_deviation",
        r"\bright superior axis\b|\bextreme axis\b|\bextreme qrs axis deviation\b",
        "morphology",
        unresolved_pattern=r"\bindeterminate (?:frontal qrs |qrs )?axis\b",
    ),
    Finding(
        "low_qrs_voltage",
        r"\blow (?:qrs )?voltage",
        "morphology",
    ),
    Finding(
        "poor_r_wave_progression",
        r"\bpoor r[ -]?wave progression\b",
        "morphology",
    ),
    Finding(
        "abnormal_r_wave_progression",
        r"\babnormal r[ -]?wave progression\b|\breversed r[ -]?wave progression\b",
        "morphology",
    ),
    Finding(
        "rsr_pattern",
        r"\brsr[']?\s*(?:\(|pattern)|\brsr'",
        "morphology",
    ),
    Finding(
        "qrs_widening",
        r"\bqrs widening\b|\bwide qrs\b|\bprolonged qrs duration\b",
        "morphology",
    ),
    Finding(
        "infarct_pattern",
        r"\binfarct(?:ion)?\b",
        "infarct_pattern",
    ),
    Finding(
        "anterior_infarct_pattern",
        r"\banterior infarct(?:ion)?\b",
        "infarct_pattern",
    ),
    Finding(
        "inferior_infarct_pattern",
        r"\binferior infarct(?:ion)?\b",
        "infarct_pattern",
    ),
    Finding(
        "septal_infarct_pattern",
        r"\bseptal infarct(?:ion)?\b",
        "infarct_pattern",
    ),
    Finding(
        "lateral_infarct_pattern",
        r"\blateral infarct(?:ion)?\b",
        "infarct_pattern",
    ),
    Finding(
        "posterior_infarct_pattern",
        r"\bposterior infarct(?:ion)?\b",
        "infarct_pattern",
    ),
    Finding(
        "anteroseptal_infarct_pattern",
        r"\banteroseptal infarct(?:ion)?\b",
        "infarct_pattern",
    ),
    Finding(
        "anterolateral_infarct_pattern",
        r"\banterolateral infarct(?:ion)?\b",
        "infarct_pattern",
    ),
    Finding(
        "inferolateral_infarct_pattern",
        r"\binferolateral infarct(?:ion)?\b",
        "infarct_pattern",
    ),
    Finding(
        "old_infarct_pattern",
        r"\b(?:old|prior|previous) (?:[a-z]+ ){0,3}infarct(?:ion)?\b|\binfarct(?:ion)?[^,;]*\bold\b",
        "infarct_pattern",
    ),
    Finding(
        "acute_infarct_or_injury_pattern",
        r"\bacute (?:[a-z]+ ){0,3}(?:infarct(?:ion)?|mi)\b|\bstemi\b|\binjury pattern\b",
        "infarct_pattern",
    ),
    Finding(
        "ischemia_pattern",
        r"\bischemi[ac]\b",
        "repolarization",
    ),
    Finding(
        "st_elevation",
        r"\bst(?:[ -]segment)? elev(?:ation|ated)?\b",
        "repolarization",
    ),
    Finding(
        "st_depression",
        r"\bst(?:[ -]segment| junctional)? depress(?:ion|ed)?\b",
        "repolarization",
    ),
    Finding(
        "t_wave_inversion",
        r"\bt[ -]wave inversion\b|\binverted t[ -]waves?\b",
        "repolarization",
    ),
    Finding(
        "t_wave_abnormality",
        r"\bt[ -]wave (?:abnormalit|changes?)|\bt abn(?:orm|rm)|\bt changes are nonspecific\b",
        "repolarization",
    ),
    Finding(
        "nonspecific_st_abnormality",
        r"\bnonspecific st (?:abnormalit|changes?)|\bst changes are nonspecific\b|\bnon[ -]specific st (?:abnormalit|changes?\b)",
        "repolarization",
    ),
    Finding(
        "nonspecific_st_t_abnormality",
        r"\b(?:nonspecific |extensive |inferior |lateral )?st[ -]t (?:abnormalit|changes?)|\bnonspecific st and t[ -]wave",
        "repolarization",
    ),
    Finding(
        "prolonged_qt",
        r"\bprolonged qt(?: interval)?\b|\bqt prolongation\b|\blong qtc? interval\b|\bprolonged qtc\b|\blong qtc\b",
        "repolarization",
    ),
    Finding(
        "short_qt",
        r"\bshort qt(?: interval)?\b|\bshort qtc(?: interval)?\b",
        "repolarization",
    ),
    Finding(
        "early_repolarization",
        r"\bearly repolarization\b|\bearly repol\b",
        "repolarization",
    ),
    Finding(
        "repolarization_abnormality",
        r"\brepolarization abnormalit|\brepol abnormalit|\brepolarization changes?\b",
        "repolarization",
    ),
    Finding(
        "pericarditis_pattern",
        r"\bpericarditis\b",
        "repolarization",
    ),
    Finding(
        "paced_rhythm",
        r"\bpaced (?:rhythm|complex)|\b(?:atrial|ventricular|electronic|demand) pacing\b|\belectronic (?:atrial|ventricular) pacemaker\b|\bpacemaker rhythm\b|\b(?:a-v|av) sequential pacemaker\b",
        "pacing",
    ),
    Finding(
        "atrial_paced_rhythm",
        r"\batrial[ -]paced\b|\belectronic atrial pacemaker\b",
        "pacing",
    ),
    Finding(
        "ventricular_paced_rhythm",
        r"\bventricular[ -]paced\b|\belectronic ventricular pacemaker\b",
        "pacing",
    ),
    Finding(
        "dual_chamber_pacing",
        r"\b(?:av|a-v) dual[ -]paced|\bdual chamber\b|\bav sequential\b|\b(?:a-v|av) sequential pacemaker\b|\ba-v sequential pacing\b",
        "pacing",
    ),
    Finding(
        "biventricular_pacing",
        r"\bbiventricular pacemaker\b|\bbiventricular pacing\b",
        "pacing",
    ),
    Finding(
        "suspected_pacemaker_failure",
        r"\bpacemaker failure\b|\bfailure to (?:sense|capture)\b",
        "pacing",
    ),
    Finding(
        "normal_ecg",
        r"\bnormal ecg\b",
        "global_summary",
        role="global_summary",
    ),
    Finding(
        "borderline_ecg",
        r"\bborderline ecg\b",
        "global_summary",
        role="global_summary",
    ),
    Finding(
        "abnormal_ecg",
        r"\babnormal ecg\b",
        "global_summary",
        role="global_summary",
    ),
)

# This annotation is kept for prepared-artifact compatibility. VT training uses the
# single ventricular_tachycardia definition above.
_NONSUSTAINED_VT = Finding(
    "nonsustained_ventricular_tachycardia",
    r"\b(?:nonsustained|non-sustained|unsustained) ventricular tachycardia\b|ventricular tachycardia,? (?:unsustained|nonsustained)",
    "rhythm",
)

STATES = {
    'unmentioned': -1,
    'explicit_negative': 0,
    'affirmed': 1,
    'uncertain': 2,
    'comparison': 3,
    'conflicting': 4,
}
COMPARISON = re.compile(
    r'\b(?:no longer|now (?:present|evident|depressed|elevated)|has replaced|have replaced|'
    r'compared (?:with|to)|comparison|previous ecg|prior ecg|less (?:evident|depressed|elevated)|'
    r'more (?:evident|depressed|elevated)|has (?:shortened|lengthened)|have (?:shortened|lengthened)|'
    r'interval change|resolved|resolution of)\b'
)
UNCERTAIN = re.compile(
    r'\b(?:possible|possibly|probable|probably|consider|suggests?|suggestive|suspect(?:ed)?|'
    r'borderline|may|might|cannot (?:rule out|exclude)|can not (?:rule out|exclude)|could|'
    r'questionable)\b|\?'
)
NEGATIVE = re.compile(r'\b(?:no evidence of|without|absent|negative for|not (?:present|seen|evident)|no)\b')
DELIMITER = re.compile(r'[,;]|\bwith\b|\band\b')
POSTFIX_UNCERTAIN = re.compile(r'^\s*(?:\?|(?:is |are )?(?:possible|probable|questionable|suspected)\b)')
POSTFIX_NEGATIVE = re.compile(r'\bnot (?:present|seen|evident)\b')
QUALITY = {
    'all_leads_missing': re.compile(r'all (?:12|twelve) leads? (?:are )?missing'),
    'poor_quality': re.compile(r'poor (?:data |signal )?quality|data quality|unsuitable for analysis|uninterpretable'),
    'lead_reversal': re.compile(r'lead reversal|electrode reversal|arm.*revers|limb.*revers'),
    'missing_or_omitted_lead': re.compile(r'leads?.*(?:missing|omitted|not analyzed)|(?:missing|omitted).*leads?'),
    'measurement_warning': re.compile(r'measurement error|measurement.*(?:unreliable|invalid)'),
    'pediatric_or_assumed_age': re.compile(r'pediatric|age not entered|assumed to be|report made without knowing'),
}
UNRESOLVED_REPORT_FLAGS = {
    'indeterminate_qrs_axis': re.compile(r'\bindeterminate (?:frontal qrs |qrs )?axis\b'),
    'regular_supraventricular_rhythm_unspecified': re.compile(r'\bregular supraventricular rhythm\b'),
}
REPORT_FLAGS = (*QUALITY, *UNRESOLVED_REPORT_FLAGS)


def normalize(text):
    text = unicodedata.normalize('NFKC', str(text)).casefold()
    text = re.sub(r'^\s*summary\s*:\s*', '', text)
    return re.sub(r'\s+', ' ', text).strip(' \t\r\n.*')


def _compile_rules(findings):
    return tuple(
        (
            re.compile(finding.pattern),
            re.compile(finding.exclude) if finding.exclude else None,
            re.compile(finding.differential_pattern) if finding.differential_pattern else None,
            re.compile(finding.unresolved_pattern) if finding.unresolved_pattern else None,
        )
        for finding in findings
    )


_RULES = _compile_rules(FINDINGS)
_ANNOTATION_RULE = _compile_rules((_NONSUSTAINED_VT,))


def _context(text, match, boundaries):
    start, end = match.span()
    left = max((end for _, end in boundaries if end <= start), default=0)
    right = min((start for start, _ in boundaries if start >= end), default=len(text))
    return text[left:right], text[left:start], text[end:right]


def _state(clause, prefix, postfix, comparative):
    if comparative:
        return 'comparison'
    # A definite morphology can have an uncertain proposed cause.
    if UNCERTAIN.search(prefix) or POSTFIX_UNCERTAIN.match(postfix):
        return 'uncertain'
    if NEGATIVE.search(prefix) or POSTFIX_NEGATIVE.search(clause):
        return 'explicit_negative'
    return 'affirmed'


def parse_statement(statement, rules=_RULES):
    return parse_normalized_statement(normalize(statement), rules)


def parse_normalized_statement(text, rules=_RULES):
    """Return indexed mentions and report flags for one normalized field."""
    mentions = set()
    comparative = bool(COMPARISON.search(text))
    boundaries = [match.span() for match in DELIMITER.finditer(text)]
    for index, (pattern, exclude, differential, unresolved) in enumerate(rules):
        differentials = list(differential.finditer(text)) if differential else ()
        for match in pattern.finditer(text):
            # A match within an explicit either/or phrase is handled as a
            # candidate below. Independent matches retain their own state.
            if any(other.start() < match.end() and match.start() < other.end() for other in differentials):
                continue
            clause, prefix, postfix = _context(text, match, boundaries)
            if exclude and exclude.search(clause):
                continue
            mentions.add((index, _state(clause, prefix, postfix, comparative)))
        for match in differentials:
            state = _state(*_context(text, match, boundaries), comparative)
            mentions.add((index, 'uncertain' if state == 'affirmed' else state))
        if unresolved:
            for match in unresolved.finditer(text):
                state = _state(*_context(text, match, boundaries), comparative)
                if state != 'explicit_negative':
                    mentions.add((index, 'comparison' if state == 'comparison' else 'uncertain'))

    flags = {name: bool(pattern.search(text)) for name, pattern in QUALITY.items()}
    for name, pattern in UNRESOLVED_REPORT_FLAGS.items():
        flags[name] = any(
            _state(*_context(text, match, boundaries), comparative) in ('affirmed', 'uncertain')
            for match in pattern.finditer(text)
        )
    return sorted(mentions), flags


REPORT_FIELDS = tuple(f"report_{index}" for index in range(18))
MASKED_STATES = (STATES["uncertain"], STATES["comparison"], STATES["conflicting"])
ANNOTATIONS = tuple(UNRESOLVED_REPORT_FLAGS)
_MENTION_BITS = {"explicit_negative": 1, "comparison": 2, "uncertain": 4, "affirmed": 8}
# Affirmed and explicitly negative conflict. Otherwise affirmed, uncertain,
# comparative, and explicitly negative take precedence in that order.
_RESOLVE = np.array([-1, 0, 3, 3, 2, 2, 2, 2, 1, 4, 1, 4, 1, 4, 1, 4], dtype=np.int8)


@lru_cache(maxsize=None)
def _encode_phrase(text):
    mentions, flags = parse_normalized_statement(text)
    historical_mentions, _ = parse_normalized_statement(normalize(text), _ANNOTATION_RULE)
    return (
        tuple((column, _MENTION_BITS[state]) for column, state in mentions)
        + tuple((len(FINDINGS), _MENTION_BITS[state]) for _, state in historical_mentions),
        tuple(index for index, name in enumerate(ANNOTATIONS) if flags[name]),
    )


def extract_report_fields(fields):
    """Resolve each ECG's 18 report fields without pooling across ECGs.

    The result is the int8 state matrix in candidate order, a nonempty-report
    mask, and the annotation arrays saved alongside the training labels.
    """
    fields = np.asarray(fields, dtype=object)
    if fields.ndim != 2 or fields.shape[1] != len(REPORT_FIELDS):
        raise ValueError("Expected one row per ECG with 18 machine report fields")

    codes, vocabulary = pd.factorize(fields.ravel(), sort=False)
    normalized = np.asarray([normalize(text) for text in vocabulary], dtype=object)
    phrase_codes, phrases = pd.factorize(normalized, sort=False)
    groups = phrase_codes[codes]
    grouped_positions = np.argsort(groups, kind="stable")
    offsets = np.cumsum(np.bincount(groups, minlength=len(phrases)))
    mention_bits = np.zeros((len(fields), len(FINDINGS) + 1), dtype=np.uint8)
    has_report = np.zeros(len(fields), dtype=bool)
    annotations = np.zeros((len(fields), len(ANNOTATIONS)), dtype=bool)
    start = 0
    for phrase, stop in zip(phrases, offsets, strict=True):
        positions = grouped_positions[start:stop]
        start = stop
        if not phrase:
            continue
        rows = np.unique(positions // len(REPORT_FIELDS))
        has_report[rows] = True
        mentions, flags = _encode_phrase(phrase)
        for column, bit in mentions:
            mention_bits[rows, column] |= bit
        for column in flags:
            annotations[rows, column] = True

    states = _RESOLVE[mention_bits]
    report_annotations = dict(zip(ANNOTATIONS, annotations.T, strict=True))
    report_annotations["nonsustained_ventricular_tachycardia_state"] = states[:, -1]
    return states[:, :-1], has_report, report_annotations


def training_targets(states, train_rows):
    """Retain current findings with an affirmative label on a training ECG."""
    support = np.count_nonzero(states[train_rows] == STATES["affirmed"], axis=0)
    return [column for column, finding in enumerate(FINDINGS)
            if finding.role == "current_finding" and support[column] > 0]


def targets_and_observed(states):
    """Return binary float32 targets and a boolean observation mask."""
    return (states == STATES["affirmed"]).astype(np.float32), ~np.isin(states, MASKED_STATES)
