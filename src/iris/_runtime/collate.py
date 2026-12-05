"""Text templates.  Byte-identical to Jeva's for text-only inputs, so a Jeva checkpoint sees the
same strings it was trained on; images simply appear inside the state or option text as
`<image:N>` placeholders that `media.Segment` renders into vision blocks."""
from __future__ import annotations

import re

from .media import Segment

_PLACEHOLDER = re.compile(r"<image:(\d+)>")


def state_question_text(state: str, question: str, decision_type: str) -> str:
    return f"Decision type: {decision_type}\nQuestion: {question}\nState:\n{state}"


def option_text(option: str, decision_type: str) -> str:
    return f"Option for {decision_type}: {option}"


def state_segment(state: Segment, question: str, decision_type: str) -> Segment:
    return state.with_text(state_question_text(state.text, question, decision_type))


def option_segment(option: Segment, decision_type: str) -> Segment:
    return option.with_text(option_text(option.text, decision_type))


def _explicit(segment: Segment) -> str:
    """The segment's text with one `<image:N>` per image, in order (added up front if absent)."""
    text = segment.text
    if segment.images and not _PLACEHOLDER.search(text):
        text = "".join(f"<image:{i + 1}>" for i in range(len(segment.images))) + ("\n" + text if text else "")
    return text


def continuation_option_segment(option: Segment, decision_type: str) -> Segment:
    """The option block as it continues a state's sequence (`candidate_conditioning: state`): the
    same text as `option_segment`, on a new line after the state (see backbone.PrefixEncoder)."""
    return option.with_text("\n" + option_text(_explicit(option), decision_type))


def conditioned_option_segment(state: Segment, option: Segment, question: str, decision_type: str) -> Segment:
    """One sequence per candidate (`candidate_conditioning: state_concat`, the reference
    implementation): the state block (as in `state_segment`) followed by the option block (as in
    `option_segment`); option image placeholders are renumbered after the state's.  Encoding this
    with last-token pooling gives a candidate vector that has attended to the state.  Candidates
    never appear in each other's sequence, so the result is invariant to candidate order; it is
    not reusable across states.  `state` shares the state pass across candidates instead and
    computes the same function up to tokenization at the state/option boundary."""
    offset = len(state.images)
    option_part = _PLACEHOLDER.sub(lambda m: f"<image:{int(m.group(1)) + offset}>", _explicit(option))
    text = state_question_text(_explicit(state), question, decision_type) + "\n" + option_text(option_part, decision_type)
    return Segment(text, tuple(state.images) + tuple(option.images))
