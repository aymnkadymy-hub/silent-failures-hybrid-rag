"""Small rank predicates for the independent stored-result checker."""


def rank_is_hit(rank: object, cutoff: int) -> bool:
    """A JSON rank is a hit only when it is a positive, one-based integer."""
    return type(rank) is int and 1 <= rank <= cutoff
