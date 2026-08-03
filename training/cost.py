"""The asymmetric business cost of a wrong forecast, and the quantile it implies.

This is the project's thesis in ~60 lines.

Under- and over-forecasting do not cost the same thing. Under-forecast and a
rider is not served: a lost fare, less the driver's share. Over-forecast and a
driver repositions to demand that is not there: some deadhead miles plus idle
time. Those are different magnitudes, and the ratio between them determines
what the *optimal* forecast is.

For an asymmetric linear loss with under-cost c_u and over-cost c_o, the
expected-cost-minimising forecast is not the mean or the median -- it is the
quantile

    q* = c_u / (c_u + c_o)

That derivation is the durable part of this module. The *number* it produces
turned out to be the interesting part, and not in the way expected.

WHAT THE ARITHMETIC ACTUALLY SAYS. This project was planned around an assumed
~2.8:1 under/over ratio implying q* ~= 0.74 -- "the right forecast is the 74th
percentile". Computing it from the constants below instead of asserting it:

    under = 0.35 x $18.00 x 0.70                  = $4.41
    over  = (1.8 x $0.62) + (12/60 x $22.00)      = $5.52
    ratio = 0.80,   q* = 0.44

So with these assumptions over-forecasting is the *more* expensive error and
the optimal forecast sits slightly BELOW the median. The `idle_minutes x
driver_hourly_opportunity` term ($4.40) dominates the over-cost, and the
original 2.8:1 figure appears to have been asserted rather than derived.

AND THE SWEEP MAKES IT WORSE, WHICH IS THE REAL FINDING. Across the 3x3 grid of
plausible values, q* ranges 0.295 .. 0.552 -- it straddles 0.5. The direction
of the asymmetry is NOT robust to the assumptions. Whether you should forecast
high or low depends on numbers nobody has measured.

That is reported rather than tuned away. Picking constants that produce a
tidier story would be the single most dishonest thing available in this
project, and the sensitivity sweep exists precisely to make that impossible to
do quietly. The defensible claim is the machinery -- "here is how you derive
the objective from the decision, and here is how sensitive it is" -- not a
headline percentile.

P_ABANDON is the weakest input: no credible published rider-abandonment rate
for NYC taxi was found, so it is a judgement call. IDLE_MINUTES and
DRIVER_HOURLY_OPPORTUNITY are equally uncited and together dominate the
over-cost, which is why the sweep varies the terms on both sides.
"""

from dataclasses import dataclass

import numpy as np

P_ABANDON = 0.35
DRIVER_MARGIN = 0.70
DEADHEAD_MILES = 1.8
COST_PER_MILE = 0.62
IDLE_MINUTES = 12.0
DRIVER_HOURLY_OPPORTUNITY = 22.0


@dataclass(frozen=True)
class CostModel:
    p_abandon: float = P_ABANDON
    driver_margin: float = DRIVER_MARGIN
    deadhead_miles: float = DEADHEAD_MILES
    cost_per_mile: float = COST_PER_MILE
    idle_minutes: float = IDLE_MINUTES
    driver_hourly_opportunity: float = DRIVER_HOURLY_OPPORTUNITY

    def under_cost_per_ride(self, median_fare: float | np.ndarray):
        """Cost of one unserved rider."""
        return self.p_abandon * median_fare * self.driver_margin

    @property
    def over_cost_per_ride(self) -> float:
        """Cost of one driver repositioned to nothing."""
        return (
            self.deadhead_miles * self.cost_per_mile
            + (self.idle_minutes / 60.0) * self.driver_hourly_opportunity
        )

    def optimal_quantile(self, median_fare: float) -> float:
        """q* = c_u / (c_u + c_o). The derivation, not a hyperparameter."""
        cu = float(self.under_cost_per_ride(median_fare))
        co = self.over_cost_per_ride
        if cu + co == 0:
            raise ValueError("degenerate cost model: both costs are zero")
        return cu / (cu + co)


def business_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    median_fare: np.ndarray,
    model: CostModel = CostModel(),
) -> float:
    """Total dollar cost of a forecast vector.

    median_fare is per-observation and comes from the data (the `total_amount`
    column, aggregated in curation) rather than being assumed -- which is what
    makes the resulting figure traceable to a real column.

    Negative fares are real in TLC data (refunds), and are clamped at zero:
    a refunded trip does not make an unserved rider *profitable*.
    """
    fare = np.maximum(np.asarray(median_fare, dtype=np.float64), 0.0)
    shortfall = np.maximum(y_true - y_pred, 0.0)
    surplus = np.maximum(y_pred - y_true, 0.0)
    return float(
        np.sum(shortfall * model.under_cost_per_ride(fare))
        + np.sum(surplus * model.over_cost_per_ride)
    )


def sweep_ratio(
    p_abandon_values: tuple[float, ...] = (0.2, 0.35, 0.5),
    cost_per_mile_values: tuple[float, ...] = (0.4, 0.62, 0.9),
    median_fare: float = 18.0,
) -> list[dict]:
    """The 3x3 sensitivity grid, as data rather than prose.

    Returned rather than printed so the caller can assert on it -- the point of
    the sweep is to check whether model *ranking* flips, which requires the
    numbers, not a paragraph claiming they do not.
    """
    out = []
    for p in p_abandon_values:
        for cpm in cost_per_mile_values:
            m = CostModel(p_abandon=p, cost_per_mile=cpm)
            out.append(
                {
                    "p_abandon": p,
                    "cost_per_mile": cpm,
                    "under_cost": float(m.under_cost_per_ride(median_fare)),
                    "over_cost": m.over_cost_per_ride,
                    "ratio": float(m.under_cost_per_ride(median_fare)) / m.over_cost_per_ride,
                    "optimal_quantile": m.optimal_quantile(median_fare),
                }
            )
    return out
