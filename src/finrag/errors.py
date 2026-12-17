"""Exceptions shared across modules."""


class StopEvaluation(RuntimeError):
    """Stop the whole evaluation instead of recording one failed question (e.g. the provider's daily quota is used up).
    With a checkpoint the questions already answered are kept, and the next run continues from there."""
