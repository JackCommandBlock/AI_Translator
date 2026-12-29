"""Keep manual overrides separate from generated text and position tags."""
import re

from ass.tags import tokenize, extract_translatable, NEWLINE_TOKEN


def finalize_text(original_ass_text, translated_text):
    if not translated_text:
        return original_ass_text
    text = re.sub(r"[\r\n]+", lambda _: r"\N", translated_text)
    text = text.replace("{", "｛").replace("}", "｝").replace(NEWLINE_TOKEN, r"\N")
    tokens = tokenize(original_ass_text)
    if not extract_translatable(tokens).strip(NEWLINE_TOKEN + " "):
        return original_ass_text + text
    # Preserve each manual override at the corresponding relative character boundary.
    length = sum(len(t.value) for t in tokens if t.kind == "text")
    if not length:
        return original_ass_text + text
    if any(t.kind == "newline" for t in tokens):
        text = re.sub(r"\\[Nnh]", "", text)
    out, consumed, start = [], 0, 0
    for token in tokens:
        if token.kind == "text":
            consumed += len(token.value)
            end = round(consumed * len(text) / length)
            out.append(text[start:end])
            start = end
        else:
            out.append(token.value)
    return "".join(out)
