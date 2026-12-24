"""Assumption-based retention campaign economics. Outputs are simulations, not measured results."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Campaign:
    customers: int                 # customers contacted
    cost_per_contact: float        # e.g. email/production/handling cost per customer
    fixed_cost: float              # set-up cost
    response_rate: float           # share of contacted customers who make an incremental purchase (0-1)
    orders_per_responder: float    # incremental orders per responding customer
    aov: float                     # average order value of those orders
    margin: float                  # contribution margin on revenue (0-1)
    discount: float = 0.0          # incentive given to responders, as a share of order value (0-1)

    def validate(self) -> None:
        if self.customers < 0 or self.cost_per_contact < 0 or self.fixed_cost < 0:
            raise ValueError("Counts and costs cannot be negative")
        for name in ("response_rate", "margin", "discount"):
            v = getattr(self, name)
            if not 0 <= v <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.orders_per_responder < 0 or self.aov < 0:
            raise ValueError("Orders and AOV cannot be negative")


def simulate(c: Campaign) -> dict:
    """Incremental revenue, contribution, cost, profit, ROI and break-even response rate.

    contribution = revenue * margin; incentive cost = revenue * discount
    total cost   = fixed + customers * cost_per_contact + incentive cost
    ROI          = (contribution - total cost) / total cost
    break-even response rate r*: customers * r* * orders * aov * (margin - discount) = fixed + customers * cost_per_contact
    """
    c.validate()
    responders = c.customers * c.response_rate
    revenue = responders * c.orders_per_responder * c.aov
    contribution = revenue * c.margin
    incentive = revenue * c.discount
    contact_cost = c.fixed_cost + c.customers * c.cost_per_contact
    total_cost = contact_cost + incentive
    profit = contribution - total_cost
    roi = profit / total_cost if total_cost > 0 else float("nan")
    unit = c.customers * c.orders_per_responder * c.aov * (c.margin - c.discount)
    breakeven = contact_cost / unit if unit > 0 else float("inf")
    return {
        "responders": responders,
        "incremental_revenue": revenue,
        "contribution": contribution,
        "incentive_cost": incentive,
        "total_cost": total_cost,
        "profit": profit,
        "roi": roi,
        "breakeven_response_rate": breakeven,
    }


def sweep(c: Campaign, rates) -> list[dict]:
    from dataclasses import replace
    return [{"response_rate": r, **simulate(replace(c, response_rate=r))} for r in rates]
