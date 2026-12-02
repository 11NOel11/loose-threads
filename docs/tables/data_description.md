## Size and characters (training text)

| party | train / val / test chars | documents | letters | digits | spaces | newlines | other | distinct | entropy |
|---|---|---|---|---|---|---|---|---|---|
| python | 1,816,024 / 85,704 / 113,011 | 140 | 53.9% | 2.6% | 28.6% | 2.7% | 12.1% | 96 | 4.79 bits |
| gutenberg | 1,800,119 / 105,006 / 105,006 | 134 | 77.0% | 0.1% | 17.0% | 2.1% | 3.7% | 89 | 4.53 bits |
| legal | 1,837,723 / 61,827 / 101,121 | 136 | 76.5% | 2.6% | 17.0% | 0.5% | 3.4% | 90 | 4.59 bits |

## Overlap between parties

Jensen-Shannon divergence of character distributions (bits; 0 = identical):

| | python | gutenberg | legal |
|---|---|---|---|
| python | 0.000 | 0.101 | 0.099 |
| gutenberg | 0.101 | 0.000 | 0.026 |
| legal | 0.099 | 0.026 | 0.000 |

Share of a party's distinct test 5-grams (row) found in a party's training text (column):

| | python | gutenberg | legal |
|---|---|---|---|
| python | 75.5% | 33.4% | 29.6% |
| gutenberg | 38.1% | 80.5% | 55.8% |
| legal | 45.4% | 67.1% | 83.0% |
