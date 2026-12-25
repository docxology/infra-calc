# Model and assumptions

The calculator uses a 30-day month and one rate per billed minute per
concurrent thread. The scenario inputs give hours used per day, thread
count, hardware expense, hardware lifespan in years, watts while in use,
electricity price per kilowatt-hour and monthly maintenance.

| Output | Calculation |
| --- | --- |
| Monthly revenue | Rate × hours per day × 60 × threads × 30 |
| Monthly hardware expense | Combined purchase cost divided by the hardware lifespan in months |
| Monthly electricity cost | Power in kilowatts × hours per day × electricity price × 30 |
| Monthly cost | Hardware expense + electricity + maintenance |
| Monthly profit | Revenue less monthly cost |
| Break-even estimate | Purchase cost divided by positive operating cash flow (revenue less electricity and maintenance), reported only when recovered within one hardware lifespan |
| Lifespan ROI | Monthly profit × lifespan in months divided by purchase cost, shown as a percentage |

The Python GPU scenarios replace the GPU purchase price and power input with
the chosen model row. They constrain concurrency by the whole number of
per-instance VRAM allocations. A GPU whose memory is below the configured
per-instance requirement has zero usable capacity; the driver stops with an
explicit infeasible-configuration diagnostic rather than reporting positive
revenue or ROI. The browser form uses editable thread counts for scenario
exploration and labels the LLM size and VRAM fields as informational. GPU and
pricing rows are bundled modeling assumptions.

When all hardware purchase costs are zero, both engines report lifespan ROI as
unavailable (`null`) because the ratio has no purchase cost to divide by. The
monthly profit and cash-flow payback calculations still use the formulas above.

The reported monthly result includes depreciation. Payback and the cumulative
profit plot use cash flow instead: the purchase and any replacements are
charged once at their timeline points, and each month's balance includes that
month's revenue less electricity and maintenance. The selected scenario's
`profitability.break_even_time_months` is a number in months when operating
cash flow recovers the purchase within one hardware lifespan and `null`
otherwise; a purchase whose first payback falls after a replacement boundary is
not reported as recovered. Each minimum-price point covers exactly the modeled
monthly cost at its daily utilization, so its operating cash flow equals
depreciation and its frontier payback equals the hardware lifespan when
capacity is positive. Frontier points with zero usable threads report `null`.
The heatmap sweep uses generic default costs and varies the plotted inputs directly.
The dashboard models billed minutes rather than measured token throughput.
Idle power, workload latency, model loading and system-specific memory
overhead require independent inputs.

[Reproduce the example](reproduction/manuscript.md) · [Documentation index](README.md)
