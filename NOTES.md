# Debugging the price prediction

Use [house_prices_debug.json](Lesson1/house_prices_debug.json) to check the neuron by hand. The three rows use made-up values that follow the rule `price = 2 × surface + 1`.

| Input (`surface_m2`) | Target (`price_mad`) |
| ---: | ---: |
| 1 | 3 |
| 2 | 5 |
| 3 | 7 |

For the middle row, set the weight to `1` and the bias to `1`. Step through these calculations in the debugger.

1. Prediction = `2 × 1 + 1 = 3`
2. Error = `3 − 5 = −2`
3. Squared loss = `(−2)² = 4`
4. Corrected weight = `1 − (−2 ÷ 2) = 2`

Assign the corrected weight to the neuron and keep the bias at `1`. The predictions should now be `3`, `5`, and `7`, with zero loss on every row.
