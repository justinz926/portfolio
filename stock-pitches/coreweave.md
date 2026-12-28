# CoreWeave · CRWV

**Long · December 2026** | [All pitches](README.md)

CoreWeave can sign a five-year contract before a GPU cluster is ready. What happens if the hardware costs more than expected and billing starts six months late?

## Financing a cluster

I used the illustrative five-year take-or-pay contract in CoreWeave’s Q3 2026 investor presentation. The example assumes $5 billion in revenue, $2 billion in initial capex and a 75% project EBITDA margin. That works out to $750 million a year before debt service.

A delayed-draw term loan covers 80% of the investment at 8% interest. On the initial $1.6 billion balance, the first year costs $128 million in interest plus $320 million of principal. That leaves $302 million before taxes, overhead and further investment.

## How much does a delay cost?

For the unlevered return I used the full upfront cost and five annual receipts of $750 million. A delay shifts each receipt back six months. An overrun increases the initial investment without raising the contract price.

| Scenario | Upfront cost | First receipt | Unlevered IRR |
|---|---:|---:|---:|
| Management illustration | $2.0B | Year 1 | 25.4% |
| Six-month delay | $2.0B | Year 1.5 | 20.9% |
| 20% cost overrun | $2.4B | Year 1 | 17.0% |
| Both | $2.4B | Year 1.5 | 14.2% |

Run `python3 project_returns.py` in this folder to [reproduce the four cases](project_returns.py) with standard Python. The calculation uses EBITDA as a cash proxy and excludes taxes, working capital, replacement spending and renewals. Debt service affects cash available to equity holders but does not enter the unlevered IRR.

## From project economics to the stock

My company DCF implied $48.52 per share against a December 10 reference price of $43.93. I assumed WACC would decline from 15.9% to 11.5% by FY31 as financing terms improved and equity risk declined. The case also relied on lower equipment costs as memory supply improved and more chips competed for inference workloads.

Holding FY27 fixed, I raised growth capex per GW above my base case by an evenly increasing amount each year. At about $23.02 billion per GW in FY34 versus $21 billion in the base case, the modeled upside disappeared. This threshold depends on the entire spending path. It measures equity upside at the reference price, not the profitability of an individual project.
