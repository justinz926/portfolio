"""Estimate CoreWeave project IRRs. Cash flows in millions of dollars, time in years."""


def irr(capex, delay):
    """Solve for the discount rate that makes the five-year project NPV zero."""
    def npv(rate):
        return sum(750 / (1 + rate) ** (year + delay) for year in range(1, 6)) - capex

    low, high = 0.0, 1.0
    if not npv(low) >= 0 >= npv(high):
        raise ValueError("Return outside the 0–100% bracket")
    for _ in range(60):
        mid = (low + high) / 2
        if npv(mid) > 0:
            low = mid
        else:
            high = mid
    return (low + high) / 2


if __name__ == "__main__":
    for cost in (2000, 2400):
        for delay in (0, 0.5):
            print(f"Capex ${cost}M | {delay:g} years late | IRR {irr(cost, delay):.1%}")
