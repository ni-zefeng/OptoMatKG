"""Identifier comparison key for archived OptoMatKG retrieval experiments."""
import re

def normalize_doi(doi):
    text = (doi or "").strip().lower()
    text = re.sub(r"^(?:doi:)?(?:https?://doi[.]org/)?(?:https://dx[.]doi[.]org/)?", "", text)
    return text.translate({ord("/"): None, ord(" "): None})
