"""Small shared betting-math helpers (American odds)."""


def american_to_prob(price):
    if price is None:
        return None
    return 100 / (price + 100) if price > 0 else -price / (-price + 100)


def payout(price):
    """Profit on a 1-unit stake if the bet wins."""
    return price / 100 if price > 0 else 100 / -price


def ev_of(prob, price):
    """Expected profit per 1 unit staked at an American price, if the true win chance were `prob`."""
    if prob is None or price is None:
        return None
    return prob * payout(price) - (1 - prob)


def fmt_price(p):
    return "n/a" if p is None else (f"+{int(p)}" if p > 0 else f"{int(p)}")
