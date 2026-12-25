# Interpretation and limits

The scenario uses editable hardware, electricity and service assumptions.
It describes the software's estimates for those inputs. It treats billed
minutes as the revenue unit and applies the energy price only during the
configured hours. The memory model uses available VRAM and a per-instance
requirement, independent of scheduling, prompt length and measured latency.

The break-even estimate divides the purchase price by positive operating cash
flow, which excludes depreciation and charges the purchase once. It is reported
only when that recovery happens within one hardware lifespan; a replacement at
the lifespan boundary makes a later payback unavailable. The monthly result
still includes depreciation, and the cumulative view charges purchases and
replacements at the relevant timeline points. These accounting and cash-flow
conventions are separate from the deployment forecast assumptions.
