"""
Follow-up question answering.

After an image or report has been analyzed, the user can ask about it in
plain language - "what happened?", "what caused this?", "is it serious?",
"what should I do now?". This module recognises that a question refers to
the previous analysis, works out what is being asked, and answers from the
stored analysis plus knowledge/*.json.

Same rule as services/explainer.py: nothing is invented. If the intent is
recognised but the knowledge base has nothing to say, the answer says so.

HOW THE PREVIOUS ANALYSIS IS FOUND

Every assistant turn is already persisted with its analysis attached (see
routes/chat_routes.py). Rather than add a second store that could drift
out of sync, this module walks the existing chat history backwards for the
most recent turn that carried one.
"""

import re

from services import knowledge_base as kb
from services.explainer import URGENCY_LABELS
from utils.logger import get_logger

logger = get_logger(__name__)

# Intent -> patterns. Ordered: the first intent whose pattern matches wins,
# so more specific intents must come first ("what caused" before "what is").
INTENT_PATTERNS = [
    (
        # Must come first: "what is the difference between these two?"
        # also matches the "cause" and "overview" patterns, and comparing
        # is the more specific reading.
        "compare",
        [
            r"\bdifference between\b",
            r"\bdiffer(?:ence|ent)\b.*\b(?:both|two|them|these|first|second|earlier|previous)\b",
            r"\b(?:compare|comparison)\b",
            r"\bwhich (?:one )?is (?:worse|better|more serious|more severe)\b",
            r"\bhow do (?:they|these|the two) (?:differ|compare)\b",
            r"\bboth (?:images?|scans?|results?|reports?)\b",
            r"\b(?:same|similar) (?:as|to) the (?:first|previous|earlier|last one)\b",
            r"\bversus\b|\bvs\.?\b",
        ],
    ),
    (
        "cause",
        [
            r"\bwhat (?:caused|causes|is causing)\b",
            r"\bwhy (?:did|do|does|is|would|has)\b",
            r"\bwhy\b.*\bhappen",
            r"\breason (?:for|behind)\b",
            r"\bhow did (?:i|this|it) (?:get|develop)\b",
            r"\bwhat (?:made|led to)\b",
            r"\bdue to what\b",
            r"\bcause of\b",
        ],
    ),
    (
        "urgency",
        [
            r"\b(?:is|are) (?:it|this|these|they) (?:serious|dangerous|bad|urgent|worrying|life threatening)\b",
            r"\bhow (?:serious|urgent|bad|worried)\b",
            r"\bshould i (?:worry|be worried|panic)\b",
            r"\bdo i need (?:to go|emergency|urgent)\b",
            r"\bis this an emergency\b",
        ],
    ),
    (
        "next_steps",
        [
            r"\bwhat (?:should|do) i do\b",
            r"\bwhat(?:'s| is) next\b",
            r"\bnext steps?\b",
            r"\bwhat happens now\b",
            r"\bhow (?:is|do) (?:it|this|they) (?:treated|treat)\b",
            r"\bwhat treatment\b",
            r"\bcan (?:it|this) be (?:cured|treated|fixed)\b",
            r"\bwho should i see\b",
        ],
    ),
    (
        "symptoms",
        [
            r"\bsymptoms?\b",
            r"\bsigns?\b",
            r"\bwhat (?:will|would|should) i (?:feel|notice|experience)\b",
            r"\bhow (?:will|would) i know\b",
        ],
    ),
    (
        "risk",
        [
            r"\brisk factors?\b",
            r"\bwho (?:gets|is at risk)\b",
            r"\bam i at risk\b",
            r"\bmore likely\b",
        ],
    ),
    (
        "questions",
        [
            r"\bwhat (?:should|can) i ask\b",
            r"\bquestions? (?:for|to ask)\b",
        ],
    ),
    (
        # "give more information about this disease", "tell me more",
        # "explain in detail", "elaborate". These are the commonest way
        # people actually ask for depth, and none of them matched before -
        # they fell through to the generic text pipeline and came back
        # with placeholder text about something unrelated.
        "overview",
        [
            r"\b(?:more|further|additional|extra) (?:information|info|detail|details)\b",
            r"\b(?:give|tell|show|provide)\b.*\b(?:information|info|detail|details|more)\b",
            r"\btell me (?:more|about)\b",
            r"\bexplain\b.*\b(?:more|detail|further|properly|clearly|again)\b",
            r"\b(?:in|with) (?:more )?detail\b",
            r"\belaborate\b",
            r"\bdescribe\b",
            r"\bwhat (?:is|are|exactly is)\b",
            r"\bfull (?:information|details|explanation)\b",
            r"\bknow more\b",
        ],
    ),
    (
        "what_happened",
        [
            r"\bwhat (?:happened|did you find|was found|does (?:it|this) say)\b",
            r"\bwhat(?:'s| is) (?:the )?(?:result|finding|diagnosis|problem|issue|wrong)\b",
            r"\bexplain (?:it|this|the result|again)\b",
            r"\bwhat does (?:it|this) mean\b",
            r"\bsummar(?:y|ise|ize)\b",
        ],
    ),
]

# Words that show the question is about the thing just analyzed rather than
# a fresh general query.
_REFERENTIAL = re.compile(
    r"\b(this|that|it|these|those|the (?:result|report|image|scan|finding|value|test)s?|my (?:result|report|scan|image)s?)\b",
    re.IGNORECASE,
)


def classify_intent(question: str) -> str | None:
    """Which kind of follow-up this is, or None if it isn't one."""
    text = (question or "").lower().strip()
    if not text:
        return None
    for intent, patterns in INTENT_PATTERNS:
        for pattern in patterns:
            if re.search(pattern, text):
                return intent
    return None


def find_last_analysis(history: list[dict]) -> dict | None:
    """The conversation's current subject: the most recent assistant turn
    that established something to ask questions about.

    Three kinds of turn count, and the third matters more than it looks.
    An answer that was itself a follow-up ("About Melanoma", produced by
    answer_named_topic) also sets the subject - otherwise a second
    question like "give me more information" finds nothing to attach to
    and falls through to the generic pipeline, which is exactly the
    "irrelevant answer after the first reply" behaviour this fixes.
    """
    for message in reversed(history or []):
        if message.get("role") != "assistant":
            continue
        metadata = message.get("metadata") or {}
        analysis = metadata.get("analysis") or {}

        if analysis.get("narrative") or analysis.get("results") or analysis.get("findings"):
            return {
                "analysis": analysis,
                "input_type": metadata.get("input_type"),
                "summary": message.get("content", ""),
            }

        followup = analysis.get("followup") or {}
        grounded_in = followup.get("grounded_in")
        if grounded_in and kb.get_condition(grounded_in):
            # Rebuild a minimal narrative so the same answer paths work.
            return {
                "analysis": {"narrative": {"condition_key": grounded_in}},
                "input_type": "medical_image",
                "summary": message.get("content", ""),
                "carried_over": True,
            }
    return None


def find_analyses(history: list[dict], limit: int = 4) -> list[dict]:
    """Every distinct analysis in this conversation, oldest first.

    Comparison questions ("what's the difference between the two?") need
    more than the most recent result, and answering them from a single
    analysis is what made the app look like it had forgotten the earlier
    upload.
    """
    found = []
    for message in history or []:
        if message.get("role") != "assistant":
            continue
        metadata = message.get("metadata") or {}
        analysis = metadata.get("analysis") or {}
        # Only real analyses - a follow-up answer is about one of these,
        # not a separate subject.
        if analysis.get("results") or analysis.get("findings"):
            found.append(
                {
                    "analysis": analysis,
                    "input_type": metadata.get("input_type"),
                    "summary": message.get("content", ""),
                }
            )
    return found[-limit:]


def _describe_analysis(entry: dict, position: str) -> str:
    """One-line description of an analysis for a comparison."""
    analysis = entry["analysis"]

    if entry.get("input_type") == "report_image":
        findings = analysis.get("findings") or []
        abnormal = analysis.get("abnormal_values") or []
        names = ", ".join(sorted({f["test_name"] for f in abnormal})) or "none"
        return (
            f"**{position} — medical report**\n"
            f"{len(findings)} value(s) read, {len(abnormal)} outside the printed range"
            f"{' (' + names + ')' if abnormal else ''}."
        )

    modality = analysis.get("selected_modality_label") or "unidentified image type"
    applicable = [
        r for r in (analysis.get("results") or []) if r.get("status") == "applicable" and r.get("success")
    ]
    if not applicable:
        return f"**{position} — {modality}**\nNo model was applicable, so there is no finding to compare."

    best = applicable[0]
    confidence = best.get("confidence")
    confidence_text = f"{round(confidence * 100)}%" if confidence is not None else "no score"
    return (
        f"**{position} — {modality}**\n"
        f"{best.get('model_name')} suggested {best.get('predicted_class')} ({confidence_text})."
    )


def _primary_class(entry: dict) -> str | None:
    applicable = [
        r
        for r in (entry["analysis"].get("results") or [])
        if r.get("status") == "applicable" and r.get("success")
    ]
    return applicable[0].get("predicted_class") if applicable else None


def _answer_comparison(analyses: list[dict]) -> tuple[str, str]:
    """(heading, body) contrasting the analyses in this conversation."""
    if len(analyses) < 2:
        return (
            "Only one result to compare",
            "There is just one analysis in this chat so far. Upload the second image or report "
            "in this same chat and then ask again — comparisons only look at results from the "
            "conversation you are in.",
        )

    recent = analyses[-2:]
    labels = ("The earlier one", "The later one")
    blocks = [_describe_analysis(entry, label) for entry, label in zip(recent, labels)]

    first_class = _primary_class(recent[0])
    second_class = _primary_class(recent[1])
    first_modality = recent[0]["analysis"].get("selected_modality")
    second_modality = recent[1]["analysis"].get("selected_modality")

    verdict = []
    if first_modality and second_modality and first_modality != second_modality:
        verdict.append(
            "These are two different kinds of image, so they were analyzed by different models. "
            "Their results are not directly comparable — each only describes its own modality."
        )
    elif first_class and second_class:
        if first_class == second_class:
            verdict.append(
                f"Both were classed the same way: **{first_class}**. That is consistency between "
                f"two runs, not confirmation — the same model making the same mistake twice would "
                f"look identical."
            )
        else:
            verdict.append(
                f"They were classed differently: **{first_class}** and **{second_class}**. "
                f"That could mean the images genuinely show different things, or that one of them "
                f"is near the model's decision boundary. An automated result cannot tell you which."
            )

    # Contrast urgency where the knowledge base covers both.
    for class_name in (first_class, second_class):
        entry = kb.get_condition(class_name) if class_name else None
        if entry and entry.get("urgency_note"):
            verdict.append(
                f"**{entry['_key'].title()}** — {URGENCY_LABELS.get(entry.get('urgency','routine'),'')}\n"
                f"{entry['urgency_note']}"
            )

    verdict.append(
        "This is a comparison of two automated outputs, not a clinical comparison. Whether two "
        "images represent a change over time is a judgement only a clinician who can see both "
        "originals should make."
    )

    return "Comparing the results in this chat", "\n\n".join(blocks + verdict)


def is_followup(question: str, history: list[dict]) -> bool:
    """True when this question should be answered against the previous
    analysis rather than treated as a standalone query.

    Requires BOTH a recognised intent and either a referential word or a
    very short question - so "what caused diabetes in general?" is still
    handled as a fresh question, while "what caused this?" is not.
    """
    if not classify_intent(question):
        return False
    if find_last_analysis(history) is None:
        return False
    text = (question or "").strip()
    return bool(_REFERENTIAL.search(text)) or len(text.split()) <= 6


# ----------------------------------------------------------------------
# Answer construction
# ----------------------------------------------------------------------


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items if item)


def _full_overview(entry: dict) -> tuple[str, str]:
    """Everything the knowledge base holds about a condition, in reading
    order. This is what "give me more information about this" should
    produce - previously the commonest phrasing matched nothing and fell
    through to the generic pipeline."""
    name = entry["_key"].title()
    parts = []

    if entry.get("what_it_is"):
        parts.append(f"**What it is**\n{entry['what_it_is']}")
    if entry.get("why_it_happens"):
        parts.append(f"**Why it happens**\n{entry['why_it_happens']}")
    if entry.get("common_symptoms"):
        parts.append("**What people commonly notice**\n" + _bullets(entry["common_symptoms"]))
    if entry.get("risk_factors"):
        parts.append("**What makes it more likely**\n" + _bullets(entry["risk_factors"]))
    if entry.get("what_happens_next"):
        parts.append(f"**How it is usually assessed**\n{entry['what_happens_next']}")
    if entry.get("urgency_note"):
        label = URGENCY_LABELS.get(entry.get("urgency", "routine"), "")
        parts.append(f"**How urgent**\n{label}\n{entry['urgency_note']}")
    if entry.get("questions_for_clinician"):
        parts.append("**Worth asking your clinician**\n" + _bullets(entry["questions_for_clinician"]))

    parts.append(
        "This is general information about the condition, not an assessment of your case. "
        "Only a clinician who can examine you is able to do that."
    )
    return f"About {name}", "\n\n".join(parts)


def _answer_from_condition(intent: str, entry: dict, narrative: dict) -> tuple[str, str]:
    """(heading, body) for a question about an image finding."""
    name = entry["_key"].title()

    if intent == "overview":
        return _full_overview(entry)

    if intent == "cause":
        body = entry.get("why_it_happens", "")
        risks = entry.get("risk_factors") or []
        if risks:
            body += "\n\nThings that make it more likely, in general:\n" + _bullets(risks)
        body += (
            "\n\nThis describes the condition in general. It cannot tell you what caused it in your "
            "case - only a clinician who knows your history can address that."
        )
        return f"What causes {name}", body

    if intent == "symptoms":
        symptoms = entry.get("common_symptoms") or []
        if not symptoms:
            return f"Symptoms of {name}", "No symptom information is recorded for this result."
        return (
            f"What people commonly notice with {name}",
            _bullets(symptoms)
            + "\n\nSymptoms vary a great deal between people, and some of these overlap with other conditions.",
        )

    if intent == "risk":
        risks = entry.get("risk_factors") or []
        if not risks:
            return f"Risk factors for {name}", "No risk-factor information is recorded for this result."
        return f"What makes {name} more likely", _bullets(risks)

    if intent == "urgency":
        urgency = narrative.get("urgency") or {}
        level = urgency.get("level", "routine")
        body = urgency.get("note") or entry.get("urgency_note", "")
        body = f"{URGENCY_LABELS.get(level, '')}\n\n{body}"
        body += (
            "\n\nThis reflects how the condition is generally handled, not an assessment of your "
            "situation. If you feel acutely unwell, seek medical care now regardless of what this says."
        )
        return f"How urgent is {name}", body.strip()

    if intent == "next_steps":
        body = entry.get("what_happens_next", "")
        body += (
            "\n\nThis prototype does not recommend treatments or medicines. What is appropriate depends "
            "on an examination and on your wider medical picture."
        )
        return f"What usually happens next with {name}", body.strip()

    if intent == "questions":
        questions = entry.get("questions_for_clinician") or []
        return "Worth asking your clinician", _bullets(questions)

    # what_happened / fallback
    parts = [narrative.get("what_we_found", ""), narrative.get("what_it_means", "")]
    return f"About this {name} result", "\n\n".join(p for p in parts if p)


def _answer_from_report(intent: str, narrative: dict) -> tuple[str, str]:
    """(heading, body) for a question about a report analysis."""
    explained = narrative.get("explained_values") or []
    flagged = [e for e in explained if e["flag"] in ("high", "low", "abnormal")]

    if intent == "cause":
        if not flagged:
            return (
                "What could explain these results",
                "Nothing in this report was flagged outside its reference range, so there is no "
                "out-of-range value to explain. If you have symptoms, they still need assessing - "
                "normal results do not rule out a problem that these particular tests don't measure.",
            )
        blocks = []
        for value in flagged:
            causes = value.get("common_causes") or []
            block = f"**{value['test_name']} ({value['flag']})** - {value.get('what_it_measures', '')}"
            if value.get("what_this_direction_means"):
                block += f"\n{value['what_this_direction_means']}"
            if causes:
                block += "\n\nCommonly associated with:\n" + _bullets(causes)
            blocks.append(block)
        body = "\n\n".join(blocks)
        body += (
            "\n\nThese are general possibilities for each test, listed independently. Working out which "
            "applies - or whether the combination points somewhere else entirely - needs a clinician "
            "who has your history and can examine you."
        )
        return "What commonly moves these values", body

    if intent == "urgency":
        urgency = narrative.get("urgency") or {}
        body = f"{URGENCY_LABELS.get(urgency.get('level', 'routine'), '')}\n\n{urgency.get('note', '')}"
        body += (
            "\n\nThis is based only on which tests were flagged, not on a clinical assessment. "
            "If you feel unwell now, seek care now."
        )
        return "How urgent are these results", body.strip()

    if intent == "next_steps":
        return "What to do next", _bullets(narrative.get("what_to_do") or [])

    if intent == "questions":
        return "Worth asking your clinician", _bullets(narrative.get("questions_for_clinician") or [])

    if intent == "overview":
        blocks = []
        for value in explained:
            block = f"**{value['test_name']}** - {value.get('what_it_measures', '')}"
            if value.get("what_this_direction_means"):
                block += f"\n\n{value['what_this_direction_means']}"
            if value.get("related_tests"):
                block += "\n\nUsually read alongside: " + ", ".join(value["related_tests"])
            blocks.append(block)
        if not blocks:
            return (
                "About this report",
                "No recognised laboratory tests were extracted from this document, so there is "
                "nothing further this prototype can explain about it.",
            )
        return "About the tests in this report", "\n\n".join(blocks)

    if intent in ("symptoms", "risk"):
        if not flagged:
            return (
                "Symptoms and this report",
                "Nothing was flagged outside range in this report, so there is no specific finding to "
                "link symptoms to. Describe your symptoms to your clinician directly.",
            )
        names = ", ".join(v["test_name"] for v in flagged)
        return (
            "Symptoms and these results",
            f"This prototype does not map lab values ({names}) onto symptoms - doing so reliably needs "
            f"clinical assessment. What it can tell you is what each test measures and what commonly "
            f"moves it; ask 'what caused this?' for that.",
        )

    parts = [narrative.get("what_we_found", ""), narrative.get("what_it_means", "")]
    return "About this report", "\n\n".join(p for p in parts if p)


def answer_named_topic(question: str) -> dict | None:
    """Answer a question that names a condition or lab test the knowledge
    base covers - "what is melanoma?", "tell me about creatinine" - with
    no prior analysis needed.

    This runs before the referential follow-up path, because naming the
    subject explicitly is a stronger signal than any pronoun.
    """
    condition = kb.find_condition_in_text(question)
    if condition is not None:
        heading, body = _full_overview(condition)
        return {
            "intent": "overview",
            "heading": heading,
            "body": body,
            "subject": condition["_key"],
            "grounded_in": condition["_key"],
        }

    analyte = kb.find_analyte_in_text(question)
    if analyte is not None:
        name = analyte["_key"].title()
        parts = [f"**What it measures**\n{analyte.get('what_it_measures', '')}"]
        if analyte.get("high_means"):
            parts.append(f"**If it is high**\n{analyte['high_means']}")
            if analyte.get("common_causes_high"):
                parts.append("Commonly associated with:\n" + _bullets(analyte["common_causes_high"]))
        if analyte.get("low_means"):
            parts.append(f"**If it is low**\n{analyte['low_means']}")
            if analyte.get("common_causes_low"):
                parts.append("Commonly associated with:\n" + _bullets(analyte["common_causes_low"]))
        if analyte.get("related_tests"):
            parts.append("**Usually read alongside**\n" + ", ".join(analyte["related_tests"]))
        if analyte.get("urgency_note"):
            parts.append(f"**Note**\n{analyte['urgency_note']}")
        parts.append(
            "Reference ranges differ between laboratories, so always compare a result against the "
            "range printed on your own report."
        )
        return {
            "intent": "overview",
            "heading": f"About {name}",
            "body": "\n\n".join(parts),
            "subject": name,
            "grounded_in": analyte["_key"],
        }

    return None


def answer_followup(question: str, history: list[dict]) -> dict | None:
    """Answer a question about a previous analysis, or about a condition
    the user named explicitly.

    Returns None if neither applies, so the caller can fall through to the
    normal text pipeline.
    """
    # A comparison spans several analyses, so it is handled before both
    # the named-topic and single-analysis paths - otherwise "what is the
    # difference between the two?" gets answered about only the last one.
    if classify_intent(question) == "compare":
        analyses = find_analyses(history)
        if analyses:
            heading, body = _answer_comparison(analyses)
            return {
                "intent": "compare",
                "heading": heading,
                "body": body,
                "subject": "the results in this chat",
                "grounded_in": "comparison",
            }

    # Naming the subject beats referring to it - "what is melanoma?" is
    # answerable whether or not anything was analyzed first.
    named = answer_named_topic(question)
    if named is not None:
        return named

    if not is_followup(question, history):
        return None

    previous = find_last_analysis(history)
    if previous is None:
        return None

    intent = classify_intent(question) or "overview"
    analysis = previous["analysis"]
    narrative = analysis.get("narrative") or {}
    input_type = previous.get("input_type")

    if input_type == "report_image":
        heading, body = _answer_from_report(intent, narrative)
        subject = "your uploaded report"
    else:
        condition_key = narrative.get("condition_key")
        entry = kb.get_condition(condition_key) if condition_key else None
        if entry is None:
            # We analyzed something, but have no background for it. Say that
            # rather than answering a question we have no basis to answer.
            return {
                "intent": intent,
                "heading": "No background available",
                "body": (
                    "I can only answer follow-up questions about findings this prototype holds "
                    "reviewed background information for, and there is none for the previous result. "
                    "Please discuss it with a qualified clinician."
                ),
                "subject": "your previous result",
                "grounded_in": None,
            }
        heading, body = _answer_from_condition(intent, entry, narrative)
        subject = "your uploaded image"

    logger.info("Answered follow-up (intent=%s, input_type=%s).", intent, input_type)
    return {
        "intent": intent,
        "heading": heading,
        "body": body.strip(),
        "subject": subject,
        "grounded_in": narrative.get("condition_key") or input_type,
    }
