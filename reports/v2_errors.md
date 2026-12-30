# Errors of qwen+denseon@20 on DEV

Written by `scripts/analyse_errors_v2.py` from the same numbers as `v2_errors.json`. Texts are cut after 15 words. The queries were picked because they went badly, so they say nothing about how common a kind of error is.

| 500 DEV queries | nDCG@10 |
|---|---|
| DenseOn | 0.569 |
| Final system | 0.602 |
| Perfect reranker of DenseOn's top 20 | 0.764 |

Reranking made 160 queries better, 72 worse and left 268 the same. For 66 queries the top 20 holds no labelled document, so no reranker can help there.

**How to read the tables.** Each document has its raw score from both models. In brackets is the z-score within the query's top 20. Final = 0.6 * z(Qwen) + 0.4 * z(DenseOn). `-` means that the system did not use a score: Qwen reorders only the top 20, and DenseOn's list ends at 100.

Verdicts go into `reports/v2_error_verdicts.json`. Running the script again copies them here and never changes them.

## The 10 queries that reranking hurt most

Largest loss of nDCG@10 against DenseOn first; among equals, the lowest final score, then the lowest query id.

Just as bad as the last one, but left out by the tie rule: `3802`, `1653`.

### 1. Market percentage growth per timeframe

Query `7230`. nDCG@10: DenseOn 1.000, final 0.500, perfect order of the top 20 1.000.

**Top 5 before reranking (DenseOn)**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 3 | `491647` | yes | 0.374 (+2.03) | -0.09 (+0.40) | +1.05 | "What you are looking for is an indicator called the ""Rate of Change (Price)"". It [...] |
| 2 | 1 | `556235` |  | 0.369 (+1.78) | 4.34 (+2.59) | +2.26 | "Well depends but ""on average"" the stock market has historically returned somewhere around 10% per [...] |
| 3 | 4 | `528576` |  | 0.364 (+1.48) | 0.47 (+0.68) | +1.00 | I am in complete agreement with you. The place i have found with the sort [...] |
| 4 | 2 | `209067` |  | 0.362 (+1.38) | 1.99 (+1.43) | +1.41 | Over a period of time greater than 10 years (keep in mind, 2000-2009 ten year [...] |
| 5 | 11 | `377659` |  | 0.348 (+0.66) | -2.57 (-0.82) | -0.23 | It would depend on a) Ones view on Markets and b) Ones nature. If one [...] |

**Top 5 after reranking**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 2 | 1 | `556235` |  | 0.369 (+1.78) | 4.34 (+2.59) | +2.26 | "Well depends but ""on average"" the stock market has historically returned somewhere around 10% per [...] |
| 4 | 2 | `209067` |  | 0.362 (+1.38) | 1.99 (+1.43) | +1.41 | Over a period of time greater than 10 years (keep in mind, 2000-2009 ten year [...] |
| 1 | 3 | `491647` | yes | 0.374 (+2.03) | -0.09 (+0.40) | +1.05 | "What you are looking for is an indicator called the ""Rate of Change (Price)"". It [...] |
| 3 | 4 | `528576` |  | 0.364 (+1.48) | 0.47 (+0.68) | +1.00 | I am in complete agreement with you. The place i have found with the sort [...] |
| 12 | 5 | `284591` |  | 0.329 (-0.38) | 0.80 (+0.84) | +0.35 | What is the importance or benefit of the assumption that high-risk is preferable for younger [...] |

**Labelled documents**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 3 | `491647` | yes | 0.374 (+2.03) | -0.09 (+0.40) | +1.05 | "What you are looking for is an indicator called the ""Rate of Change (Price)"". It [...] |

**Verdict:**

### 2. Square reported my credit card transactions as personal income?

Query `1977`. nDCG@10: DenseOn 1.000, final 0.631, perfect order of the top 20 1.000.

**Top 5 before reranking (DenseOn)**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 2 | `212661` | yes | 0.538 (+2.50) | 5.02 (+1.06) | +1.63 | Square is a company. They need to detail as part of their corporate taxes all [...] |
| 2 | 1 | `543942` |  | 0.508 (+1.90) | 6.95 (+1.85) | +1.87 | "That would not count as income since you would essentially be transferring money ""between accounts"", [...] |
| 3 | 3 | `74774` |  | 0.480 (+1.31) | 6.36 (+1.61) | +1.49 | "If she reported the income on the business return, I'd treat this as a ""mail [...] |
| 4 | 6 | `347637` |  | 0.459 (+0.89) | 3.38 (+0.39) | +0.59 | I used square in the past for personal yard sale and they did not transfer [...] |
| 5 | 4 | `346444` |  | 0.453 (+0.76) | 4.64 (+0.91) | +0.85 | What I should have done in the first place was just ask them. From their [...] |

**Top 5 after reranking**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 2 | 1 | `543942` |  | 0.508 (+1.90) | 6.95 (+1.85) | +1.87 | "That would not count as income since you would essentially be transferring money ""between accounts"", [...] |
| 1 | 2 | `212661` | yes | 0.538 (+2.50) | 5.02 (+1.06) | +1.63 | Square is a company. They need to detail as part of their corporate taxes all [...] |
| 3 | 3 | `74774` |  | 0.480 (+1.31) | 6.36 (+1.61) | +1.49 | "If she reported the income on the business return, I'd treat this as a ""mail [...] |
| 5 | 4 | `346444` |  | 0.453 (+0.76) | 4.64 (+0.91) | +0.85 | What I should have done in the first place was just ask them. From their [...] |
| 6 | 5 | `172518` |  | 0.447 (+0.63) | 4.23 (+0.74) | +0.70 | "There's no difference between ""individual"" and ""business"" in this context. What is a personal transaction [...] |

**Labelled documents**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 2 | `212661` | yes | 0.538 (+2.50) | 5.02 (+1.06) | +1.63 | Square is a company. They need to detail as part of their corporate taxes all [...] |

**Verdict:**

### 3. Does re-financing an FHA-insured mortgage incur the UFMIP again?

Query `5055`. nDCG@10: DenseOn 1.000, final 0.631, perfect order of the top 20 1.000.

**Top 5 before reranking (DenseOn)**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 2 | `465905` | yes | 0.453 (+1.96) | 2.16 (+1.30) | +1.57 | When you got your original HUD backed mortgage there were three options: monthly, annual and [...] |
| 2 | 3 | `383849` |  | 0.452 (+1.93) | 0.61 (+0.92) | +1.32 | In the spring of this year FHA increased their rates for Mortgage Protection insurance. (I [...] |
| 3 | 1 | `354434` |  | 0.442 (+1.66) | 4.38 (+1.85) | +1.78 | If you're refinancing a conforming (Fannie Mae or Freddie Mac) mortgage, don't go with an [...] |
| 4 | 5 | `427283` |  | 0.440 (+1.62) | -2.46 (+0.16) | +0.74 | FHA doesn't have PMI which stands for Private Mortgage Insurance. MI for Mortgage Insurance is [...] |
| 5 | 9 | `170511` |  | 0.392 (+0.28) | -3.66 (-0.14) | +0.03 | FHA insured loans must 'go hand in hand' with PMI, because the FHA element is [...] |

**Top 5 after reranking**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 3 | 1 | `354434` |  | 0.442 (+1.66) | 4.38 (+1.85) | +1.78 | If you're refinancing a conforming (Fannie Mae or Freddie Mac) mortgage, don't go with an [...] |
| 1 | 2 | `465905` | yes | 0.453 (+1.96) | 2.16 (+1.30) | +1.57 | When you got your original HUD backed mortgage there were three options: monthly, annual and [...] |
| 2 | 3 | `383849` |  | 0.452 (+1.93) | 0.61 (+0.92) | +1.32 | In the spring of this year FHA increased their rates for Mortgage Protection insurance. (I [...] |
| 8 | 4 | `331255` |  | 0.386 (+0.12) | 1.73 (+1.20) | +0.76 | Streamline refinance is the way to go. You don't have to stay with the same [...] |
| 4 | 5 | `427283` |  | 0.440 (+1.62) | -2.46 (+0.16) | +0.74 | FHA doesn't have PMI which stands for Private Mortgage Insurance. MI for Mortgage Insurance is [...] |

**Labelled documents**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 2 | `465905` | yes | 0.453 (+1.96) | 2.16 (+1.30) | +1.57 | When you got your original HUD backed mortgage there were three options: monthly, annual and [...] |

**Verdict:**

### 4. Calculate how much interest I will pay given a creditcard balance and a monthly payment?

Query `5625`. nDCG@10: DenseOn 1.000, final 0.631, perfect order of the top 20 1.000.

**Top 5 before reranking (DenseOn)**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 2 | `217991` | yes | 0.553 (+2.79) | 4.53 (+0.87) | +1.64 | At the end of each period, add the interest, in this case an easy 1%, [...] |
| 2 | 3 | `263949` |  | 0.531 (+2.08) | 5.09 (+1.16) | +1.53 | "Banks have to disclose up front the Annual Percentage Rate or interest rate that will [...] |
| 3 | 1 | `117602` |  | 0.503 (+1.21) | 7.25 (+2.29) | +1.86 | "Basically, your CC is (if normal) compounded monthly, based on a yearly APR. To calculate [...] |
| 4 | 4 | `54189` |  | 0.501 (+1.14) | 4.66 (+0.94) | +1.02 | "In the U.S., when you receive your credit card bill each month there's a ""minimum [...] |
| 5 | 5 | `200875` |  | 0.482 (+0.56) | 3.61 (+0.39) | +0.46 | Interest per month is 12th root of annual interest, or a multiplier of about 1.0327%. [...] |

**Top 5 after reranking**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 3 | 1 | `117602` |  | 0.503 (+1.21) | 7.25 (+2.29) | +1.86 | "Basically, your CC is (if normal) compounded monthly, based on a yearly APR. To calculate [...] |
| 1 | 2 | `217991` | yes | 0.553 (+2.79) | 4.53 (+0.87) | +1.64 | At the end of each period, add the interest, in this case an easy 1%, [...] |
| 2 | 3 | `263949` |  | 0.531 (+2.08) | 5.09 (+1.16) | +1.53 | "Banks have to disclose up front the Annual Percentage Rate or interest rate that will [...] |
| 4 | 4 | `54189` |  | 0.501 (+1.14) | 4.66 (+0.94) | +1.02 | "In the U.S., when you receive your credit card bill each month there's a ""minimum [...] |
| 5 | 5 | `200875` |  | 0.482 (+0.56) | 3.61 (+0.39) | +0.46 | Interest per month is 12th root of annual interest, or a multiplier of about 1.0327%. [...] |

**Labelled documents**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 2 | `217991` | yes | 0.553 (+2.79) | 4.53 (+0.87) | +1.64 | At the end of each period, add the interest, in this case an easy 1%, [...] |

**Verdict:**

### 5. SBI term deposit versus SBI bonds

Query `7066`. nDCG@10: DenseOn 1.000, final 0.631, perfect order of the top 20 1.000.

**Top 5 before reranking (DenseOn)**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 2 | `304153` | yes | 0.464 (+2.69) | 2.20 (+0.86) | +1.59 | I wrote one to check against the N3 to N6 bonds: http://capitalmind.in/2011/03/sbi-bond-yield-calculator/ Things to note: |
| 2 | 1 | `131635` |  | 0.447 (+2.22) | 4.84 (+1.58) | +1.84 | "Like Dheer said, the demand for shorter term money is greater than for longer term [...] |
| 3 | 3 | `346009` |  | 0.415 (+1.27) | 3.87 (+1.31) | +1.30 | The bond will rank below depositors, so it's riskier than the savings account. The savings [...] |
| 4 | 10 | `470177` |  | 0.386 (+0.46) | -2.23 (-0.35) | -0.03 | Its based on demand and supply and what Bank think the future rates would be. [...] |
| 5 | 4 | `260984` |  | 0.386 (+0.45) | 2.32 (+0.89) | +0.71 | There are a few other factors possible here: Taxes - Something you don't mention is [...] |

**Top 5 after reranking**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 2 | 1 | `131635` |  | 0.447 (+2.22) | 4.84 (+1.58) | +1.84 | "Like Dheer said, the demand for shorter term money is greater than for longer term [...] |
| 1 | 2 | `304153` | yes | 0.464 (+2.69) | 2.20 (+0.86) | +1.59 | I wrote one to check against the N3 to N6 bonds: http://capitalmind.in/2011/03/sbi-bond-yield-calculator/ Things to note: |
| 3 | 3 | `346009` |  | 0.415 (+1.27) | 3.87 (+1.31) | +1.30 | The bond will rank below depositors, so it's riskier than the savings account. The savings [...] |
| 5 | 4 | `260984` |  | 0.386 (+0.45) | 2.32 (+0.89) | +0.71 | There are a few other factors possible here: Taxes - Something you don't mention is [...] |
| 7 | 5 | `288663` |  | 0.378 (+0.22) | 2.26 (+0.87) | +0.61 | There is no single 'market interest rate'; there are myriad interest rates that vary by [...] |

**Labelled documents**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 2 | `304153` | yes | 0.464 (+2.69) | 2.20 (+0.86) | +1.59 | I wrote one to check against the N3 to N6 bonds: http://capitalmind.in/2011/03/sbi-bond-yield-calculator/ Things to note: |

**Verdict:**

### 6. Relative merits of Petrobras as an investment

Query `7664`. nDCG@10: DenseOn 1.000, final 0.631, perfect order of the top 20 1.000.

**Top 5 before reranking (DenseOn)**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 2 | `83609` | yes | 0.356 (+2.39) | -3.16 (+1.41) | +1.80 | Could be risky, consider that some of their assets in Bolivia were nationalized. |
| 2 | 1 | `113619` |  | 0.355 (+2.33) | -1.84 (+1.85) | +2.04 | "I mean, in the eyes of investors it is a good investment. &gt; ""Demand for [...] |
| 3 | 5 | `472067` |  | 0.339 (+1.39) | -8.91 (-0.52) | +0.25 | You are comparing apples and oranges: the charts show the capital appreciation excluding dividends. If [...] |
| 4 | 8 | `508753` |  | 0.321 (+0.39) | -8.03 (-0.23) | +0.02 | Typically a private company is hit by demand supply issues and cost of inputs. In [...] |
| 5 | 4 | `366626` |  | 0.320 (+0.33) | -5.43 (+0.65) | +0.52 | For an investor , I understand its a higher return on investment; but I was [...] |

**Top 5 after reranking**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 2 | 1 | `113619` |  | 0.355 (+2.33) | -1.84 (+1.85) | +2.04 | "I mean, in the eyes of investors it is a good investment. &gt; ""Demand for [...] |
| 1 | 2 | `83609` | yes | 0.356 (+2.39) | -3.16 (+1.41) | +1.80 | Could be risky, consider that some of their assets in Bolivia were nationalized. |
| 18 | 3 | `581642` |  | 0.297 (-0.95) | -1.17 (+2.07) | +0.86 | I am not sure what a Brazilian equivalent is but you could just do an [...] |
| 5 | 4 | `366626` |  | 0.320 (+0.33) | -5.43 (+0.65) | +0.52 | For an investor , I understand its a higher return on investment; but I was [...] |
| 3 | 5 | `472067` |  | 0.339 (+1.39) | -8.91 (-0.52) | +0.25 | You are comparing apples and oranges: the charts show the capital appreciation excluding dividends. If [...] |

**Labelled documents**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 2 | `83609` | yes | 0.356 (+2.39) | -3.16 (+1.41) | +1.80 | Could be risky, consider that some of their assets in Bolivia were nationalized. |

**Verdict:**

### 7. When after a companys IPO date can I purchase shares?

Query `8159`. nDCG@10: DenseOn 1.000, final 0.631, perfect order of the top 20 1.000.

**Top 5 before reranking (DenseOn)**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 2 | `591436` | yes | 0.532 (+2.74) | 4.38 (+1.42) | +1.95 | You can purchase stock immediately in the open market on the day of the IPO [...] |
| 2 | 1 | `44461` |  | 0.500 (+1.91) | 6.10 (+2.17) | +2.06 | "Yes, you could buy a stock on the day of its IPO. I'm a college [...] |
| 3 | 3 | `200894` |  | 0.492 (+1.69) | 3.75 (+1.15) | +1.37 | By definition, an IPO'd stock is publicly traded, and you can buy shares if you [...] |
| 4 | 5 | `553896` |  | 0.453 (+0.67) | 2.13 (+0.46) | +0.54 | Some brokers have a number of shares they can offer their customers, but the small [...] |
| 5 | 4 | `529402` |  | 0.443 (+0.41) | 2.60 (+0.66) | +0.56 | It depends a large part on your broker's relationship with the issuing bank how early [...] |

**Top 5 after reranking**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 2 | 1 | `44461` |  | 0.500 (+1.91) | 6.10 (+2.17) | +2.06 | "Yes, you could buy a stock on the day of its IPO. I'm a college [...] |
| 1 | 2 | `591436` | yes | 0.532 (+2.74) | 4.38 (+1.42) | +1.95 | You can purchase stock immediately in the open market on the day of the IPO [...] |
| 3 | 3 | `200894` |  | 0.492 (+1.69) | 3.75 (+1.15) | +1.37 | By definition, an IPO'd stock is publicly traded, and you can buy shares if you [...] |
| 5 | 4 | `529402` |  | 0.443 (+0.41) | 2.60 (+0.66) | +0.56 | It depends a large part on your broker's relationship with the issuing bank how early [...] |
| 4 | 5 | `553896` |  | 0.453 (+0.67) | 2.13 (+0.46) | +0.54 | Some brokers have a number of shares they can offer their customers, but the small [...] |

**Labelled documents**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 2 | `591436` | yes | 0.532 (+2.74) | 4.38 (+1.42) | +1.95 | You can purchase stock immediately in the open market on the day of the IPO [...] |

**Verdict:**

### 8. Is there a website with options chain charts?

Query `8289`. nDCG@10: DenseOn 1.000, final 0.631, perfect order of the top 20 1.000.

**Top 5 before reranking (DenseOn)**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 2 | `511861` | yes | 0.518 (+2.82) | 4.18 (+1.33) | +1.93 | http://dailyfinance.com Enter a stock ticker, then click on the Chain link to the left. Then, [...] |
| 2 | 1 | `107801` |  | 0.506 (+2.51) | 5.10 (+1.63) | +1.98 | "A number of sites provide delayed option chains online. Yahoo Finance is one example: I [...] |
| 3 | 3 | `423177` |  | 0.433 (+0.58) | 3.27 (+1.04) | +0.86 | You can do it graphically at zignals.com and freestockcharts.com. |
| 4 | 10 | `306104` |  | 0.431 (+0.53) | -1.64 (-0.52) | -0.10 | Not that I am aware. There are times that an option is available, but none [...] |
| 5 | 5 | `425561` |  | 0.427 (+0.42) | 2.38 (+0.76) | +0.62 | Agree with some of the posts above - Barchart is a good source for finding [...] |

**Top 5 after reranking**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 2 | 1 | `107801` |  | 0.506 (+2.51) | 5.10 (+1.63) | +1.98 | "A number of sites provide delayed option chains online. Yahoo Finance is one example: I [...] |
| 1 | 2 | `511861` | yes | 0.518 (+2.82) | 4.18 (+1.33) | +1.93 | http://dailyfinance.com Enter a stock ticker, then click on the Chain link to the left. Then, [...] |
| 3 | 3 | `423177` |  | 0.433 (+0.58) | 3.27 (+1.04) | +0.86 | You can do it graphically at zignals.com and freestockcharts.com. |
| 8 | 4 | `60284` |  | 0.411 (+0.01) | 3.91 (+1.25) | +0.75 | One of the most useful ways to depict Open, High, Low, Close, and Volume is [...] |
| 5 | 5 | `425561` |  | 0.427 (+0.42) | 2.38 (+0.76) | +0.62 | Agree with some of the posts above - Barchart is a good source for finding [...] |

**Labelled documents**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 2 | `511861` | yes | 0.518 (+2.82) | 4.18 (+1.33) | +1.93 | http://dailyfinance.com Enter a stock ticker, then click on the Chain link to the left. Then, [...] |

**Verdict:**

### 9. Employer no longer withholds, how do I self administer 401k

Query `868`. nDCG@10: DenseOn 0.631, final 0.289, perfect order of the top 20 1.000.

**Top 5 before reranking (DenseOn)**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 1 | `267609` |  | 0.469 (+2.51) | 3.78 (+0.85) | +1.51 | You setup a self-directed solo 401k by paying a one time fee for a company [...] |
| 2 | 10 | `408724` | yes | 0.447 (+1.40) | 1.66 (-0.68) | +0.15 | You can't be doing it yourself. Only your employer can do it. If the employer [...] |
| 3 | 3 | `492659` |  | 0.445 (+1.31) | 3.77 (+0.85) | +1.03 | Your question implies that you are 70-1/2, and not employed by this company. (Note - [...] |
| 4 | 8 | `593356` |  | 0.441 (+1.09) | 2.57 (-0.02) | +0.42 | Fidelity Investments offers Solo 401(k) plans without any management fees. The plan administrator is typically [...] |
| 5 | 5 | `168890` |  | 0.438 (+0.96) | 3.18 (+0.42) | +0.63 | Companies usually have a minimum account balance required to keep a 401k for former employees. [...] |

**Top 5 after reranking**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 1 | `267609` |  | 0.469 (+2.51) | 3.78 (+0.85) | +1.51 | You setup a self-directed solo 401k by paying a one time fee for a company [...] |
| 8 | 2 | `139363` |  | 0.422 (+0.15) | 4.92 (+1.67) | +1.06 | "As long as you're willing to pay the taxes and the penalties, once you're no [...] |
| 3 | 3 | `492659` |  | 0.445 (+1.31) | 3.77 (+0.85) | +1.03 | Your question implies that you are 70-1/2, and not employed by this company. (Note - [...] |
| 9 | 4 | `532839` |  | 0.420 (+0.02) | 4.20 (+1.15) | +0.70 | OK, so first of all, employers don't set up IRAs. IRA stands for Individual Retirement [...] |
| 5 | 5 | `168890` |  | 0.438 (+0.96) | 3.18 (+0.42) | +0.63 | Companies usually have a minimum account balance required to keep a 401k for former employees. [...] |

**Labelled documents**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 2 | 10 | `408724` | yes | 0.447 (+1.40) | 1.66 (-0.68) | +0.15 | You can't be doing it yourself. Only your employer can do it. If the employer [...] |

**Verdict:**

### 10. Why can't I withdraw the $57 in my account?

Query `3312`. nDCG@10: DenseOn 0.307, final 0.000, perfect order of the top 20 1.000.

**Top 5 before reranking (DenseOn)**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 2 | `33376` |  | 0.380 (+2.45) | 1.20 (+0.68) | +1.39 | I recommend talking to your parents. You may be able to convert the account to [...] |
| 2 | 1 | `158511` |  | 0.370 (+2.04) | 5.12 (+2.34) | +2.22 | You can't just move money out at will because of IRS rules for the account. [...] |
| 3 | 15 | `91804` | yes | 0.356 (+1.46) | -4.48 (-1.73) | -0.46 | Is there a debit card accessing this account? When you spend money on a debit [...] |
| 4 | 3 | `75735` |  | 0.350 (+1.19) | 0.88 (+0.54) | +0.80 | I called Bank of America today about the same problem on my account. The service [...] |
| 5 | 9 | `572951` |  | 0.329 (+0.30) | -1.35 (-0.41) | -0.12 | From personal experience, I can tell you that bank account numbers are not unique. Someone [...] |

**Top 5 after reranking**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 2 | 1 | `158511` |  | 0.370 (+2.04) | 5.12 (+2.34) | +2.22 | You can't just move money out at will because of IRS rules for the account. [...] |
| 1 | 2 | `33376` |  | 0.380 (+2.45) | 1.20 (+0.68) | +1.39 | I recommend talking to your parents. You may be able to convert the account to [...] |
| 4 | 3 | `75735` |  | 0.350 (+1.19) | 0.88 (+0.54) | +0.80 | I called Bank of America today about the same problem on my account. The service [...] |
| 9 | 4 | `374020` |  | 0.320 (-0.11) | 2.80 (+1.36) | +0.77 | "This will depend on individual bank policy. Federal Reserve Regulation D is the regulation that [...] |
| 6 | 5 | `278666` |  | 0.326 (+0.17) | 1.98 (+1.01) | +0.67 | Whether or not you have money in your account will not necessarily stop them withdrawing [...] |

**Labelled documents**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 3 | 15 | `91804` | yes | 0.356 (+1.46) | -4.48 (-1.73) | -0.46 | Is there a debit card accessing this account? When you spend money on a debit [...] |
| 19 | 16 | `209718` | yes | 0.299 (-0.97) | -1.05 (-0.28) | -0.55 | Given you mention a check clearing, in addition to debit card holds as JoeTaxpayer notes, [...] |

**Verdict:**

## The 10 lowest scores with a labelled document in the top 20

Lowest final nDCG@10 first; among equals, the largest loss against DenseOn, then the lowest query id. Queries of the first list are left out.

### 11. Can I pay estimated taxes based on last year's taxes if I anticipate more income this year?

Query `745`. nDCG@10: DenseOn 0.000, final 0.000, perfect order of the top 20 1.000.

**Top 5 before reranking (DenseOn)**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 1 | `127974` |  | 0.564 (+2.96) | 8.83 (+2.48) | +2.67 | There is a shortcut you can use when calculating federal estimated taxes. Some states may [...] |
| 2 | 2 | `418871` |  | 0.520 (+1.62) | 7.70 (+1.79) | +1.72 | "You can simply use the previous year's tax liability as your basis for payments. Take [...] |
| 3 | 7 | `82284` |  | 0.500 (+0.98) | 4.18 (-0.34) | +0.19 | "See Publication 505, specifically the section on ""Annualized Income Installment Method"", which says: If you [...] |
| 4 | 4 | `85672` |  | 0.494 (+0.80) | 6.36 (+0.98) | +0.91 | I'm also self employed. Your circumstances may be different, but my accountant told me there [...] |
| 5 | 3 | `488954` |  | 0.492 (+0.73) | 6.54 (+1.09) | +0.95 | "The heart of the question is: why can't Bill just pay whatever he owes based [...] |

**Top 5 after reranking**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 1 | `127974` |  | 0.564 (+2.96) | 8.83 (+2.48) | +2.67 | There is a shortcut you can use when calculating federal estimated taxes. Some states may [...] |
| 2 | 2 | `418871` |  | 0.520 (+1.62) | 7.70 (+1.79) | +1.72 | "You can simply use the previous year's tax liability as your basis for payments. Take [...] |
| 5 | 3 | `488954` |  | 0.492 (+0.73) | 6.54 (+1.09) | +0.95 | "The heart of the question is: why can't Bill just pay whatever he owes based [...] |
| 4 | 4 | `85672` |  | 0.494 (+0.80) | 6.36 (+0.98) | +0.91 | I'm also self employed. Your circumstances may be different, but my accountant told me there [...] |
| 11 | 5 | `499502` |  | 0.458 (-0.29) | 5.96 (+0.74) | +0.33 | "It's likely you don't have to make estimated tax payments if this is your first [...] |

**Labelled documents**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 19 | 16 | `191965` | yes | 0.436 (-0.97) | 4.29 (-0.27) | -0.55 | You're interpreting this correctly. Furthermore, if your total tax liability is less than \$1000, you [...] |

**Verdict:**

### 12. Pay Yourself With Credit Card Make Money With Cash Back [duplicate]

Query `837`. nDCG@10: DenseOn 0.000, final 0.000, perfect order of the top 20 0.613.

**Top 5 before reranking (DenseOn)**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 1 | `345482` |  | 0.465 (+2.92) | 2.91 (+0.80) | +1.65 | "in theory, yes. in practice, no. largely because merchants pay a fee to process credit [...] |
| 2 | 2 | `281732` |  | 0.438 (+1.75) | 3.93 (+1.21) | +1.43 | "There may be a confusion here: I don't think you can get cash back at [...] |
| 3 | 3 | `410728` |  | 0.430 (+1.39) | 4.38 (+1.39) | +1.39 | If you had a CC issuer that allowed you to do bill-pay this way, I [...] |
| 4 | 4 | `441342` |  | 0.414 (+0.66) | 3.88 (+1.19) | +0.98 | In a similar situation I wrote about How I Made \$4,000+ on a Cash Back [...] |
| 5 | 10 | `365873` |  | 0.412 (+0.56) | -0.82 (-0.69) | -0.19 | 1) Every credit card company charges vendors a fee. That's sufficient to make an acceptable [...] |

**Top 5 after reranking**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 1 | `345482` |  | 0.465 (+2.92) | 2.91 (+0.80) | +1.65 | "in theory, yes. in practice, no. largely because merchants pay a fee to process credit [...] |
| 2 | 2 | `281732` |  | 0.438 (+1.75) | 3.93 (+1.21) | +1.43 | "There may be a confusion here: I don't think you can get cash back at [...] |
| 3 | 3 | `410728` |  | 0.430 (+1.39) | 4.38 (+1.39) | +1.39 | If you had a CC issuer that allowed you to do bill-pay this way, I [...] |
| 4 | 4 | `441342` |  | 0.414 (+0.66) | 3.88 (+1.19) | +0.98 | In a similar situation I wrote about How I Made \$4,000+ on a Cash Back [...] |
| 7 | 5 | `304006` |  | 0.405 (+0.25) | 4.29 (+1.36) | +0.92 | You said: Use a credit card (to get my 3% Cash back) to withdraw cash [...] |

**Labelled documents**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 12 | 12 | `306874` | yes | 0.386 (-0.58) | 0.72 (-0.08) | -0.28 | The idea is old as dirt, and some millions of people had it before you. [...] |
| over 100 | over 100 | `307701` | yes | - | - | - | This is basically a form of credit card kiting, it's not necessarily illegal but it [...] |

**Verdict:**

### 13. Using a Roth IRA instead of a college savings account

Query `2782`. nDCG@10: DenseOn 0.000, final 0.000, perfect order of the top 20 1.000.

**Top 5 before reranking (DenseOn)**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 5 | `576528` |  | 0.481 (+1.72) | -0.89 (-0.33) | +0.49 | It's really a calculated risk. The most you gain is for the growth to be [...] |
| 2 | 3 | `25814` |  | 0.479 (+1.59) | 0.84 (+0.42) | +0.89 | If you are absolutely sure you will need the money in the next year or [...] |
| 3 | 1 | `416240` |  | 0.477 (+1.43) | 4.65 (+2.07) | +1.81 | Look into the Coverdell Education Savings Account (ESA). This is like a Roth IRA for [...] |
| 4 | 15 | `32671` |  | 0.472 (+1.10) | -3.20 (-1.32) | -0.35 | "The receiving Roth IRA custodian will almost certainly not charge you anything; they are eager [...] |
| 5 | 11 | `71232` |  | 0.469 (+0.91) | -2.50 (-1.02) | -0.25 | Nice idea, but you will have a potential problem. State lawmakers have already considered this [...] |

**Top 5 after reranking**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 3 | 1 | `416240` |  | 0.477 (+1.43) | 4.65 (+2.07) | +1.81 | Look into the Coverdell Education Savings Account (ESA). This is like a Roth IRA for [...] |
| 6 | 2 | `8542` |  | 0.467 (+0.83) | 5.00 (+2.22) | +1.66 | Please either remove the \$50 going to the 529 plan or move it into a [...] |
| 2 | 3 | `25814` |  | 0.479 (+1.59) | 0.84 (+0.42) | +0.89 | If you are absolutely sure you will need the money in the next year or [...] |
| 8 | 4 | `149367` |  | 0.464 (+0.63) | 1.84 (+0.85) | +0.76 | "If you have wage income that is reported on a W2 form, you can contribute [...] |
| 1 | 5 | `576528` |  | 0.481 (+1.72) | -0.89 (-0.33) | +0.49 | It's really a calculated risk. The most you gain is for the growth to be [...] |

**Labelled documents**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 18 | 13 | `230888` | yes | 0.439 (-1.00) | 0.12 (+0.11) | -0.33 | The problem with this plan is that in order for your children to put money [...] |
| 19 | 16 | `151544` | yes | 0.438 (-1.06) | -0.08 (+0.03) | -0.41 | "One problem with this plan is that the individual must have earned income to contribute [...] |

**Verdict:**

### 14. Home (re)Finance and Providing Additional Information

Query `4750`. nDCG@10: DenseOn 0.000, final 0.000, perfect order of the top 20 1.000.

**Top 5 before reranking (DenseOn)**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 1 | `440063` |  | 0.344 (+2.45) | 0.77 (+2.31) | +2.37 | bank islam home financing,bank rakyat home financing,home refinancing best rates,refinancing,refinancing a home,refinancing home after 1 [...] |
| 2 | 2 | `503444` |  | 0.342 (+2.36) | -0.66 (+1.43) | +1.80 | Find today's latest refinance rates and new home loan rates and learn more from featured [...] |
| 3 | 5 | `64887` |  | 0.329 (+1.58) | -2.84 (+0.07) | +0.67 | The particular Virginia improve the look of refinance is certainly one the most effective options [...] |
| 4 | 8 | `227910` |  | 0.313 (+0.61) | -2.93 (+0.01) | +0.25 | For providing financing assistance to the clients, Invoice Finance and Factoring Services are provided by [...] |
| 5 | 6 | `2860` |  | 0.309 (+0.31) | -1.95 (+0.63) | +0.50 | "I'm not aware that any US bank has any way to access your credit rating [...] |

**Top 5 after reranking**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 1 | `440063` |  | 0.344 (+2.45) | 0.77 (+2.31) | +2.37 | bank islam home financing,bank rakyat home financing,home refinancing best rates,refinancing,refinancing a home,refinancing home after 1 [...] |
| 2 | 2 | `503444` |  | 0.342 (+2.36) | -0.66 (+1.43) | +1.80 | Find today's latest refinance rates and new home loan rates and learn more from featured [...] |
| 10 | 3 | `462367` |  | 0.295 (-0.51) | -0.23 (+1.69) | +0.81 | Questions regarding loans, refinancing, mortgages, credit cards, investing and anything else that may be related [...] |
| 8 | 4 | `583631` |  | 0.304 (+0.05) | -1.20 (+1.09) | +0.67 | "BankLibra is a financial website, one of India's leading and amongst most valuable financial services [...] |
| 3 | 5 | `64887` |  | 0.329 (+1.58) | -2.84 (+0.07) | +0.67 | The particular Virginia improve the look of refinance is certainly one the most effective options [...] |

**Labelled documents**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 11 | 17 | `232279` | yes | 0.294 (-0.58) | -4.16 (-0.75) | -0.68 | I have never had a lender ask my budget, only my income, savings, credit rating [...] |

**Verdict:**

### 15. What is an accounting term that factors growth as a function of time and discount rate?

Query `5167`. nDCG@10: DenseOn 0.000, final 0.000, perfect order of the top 20 1.000.

**Top 5 before reranking (DenseOn)**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 5 | `453656` |  | 0.405 (+1.60) | -1.73 (-0.12) | +0.57 | you are discounting the cash used, the discount rate for cash should be whatever you [...] |
| 2 | 1 | `112342` |  | 0.401 (+1.41) | 1.91 (+1.21) | +1.29 | This is called the gordon growth model (or dividend discount model). This is one way [...] |
| 3 | 7 | `87675` |  | 0.400 (+1.36) | -1.48 (-0.03) | +0.52 | Same question had popped up in our office,and we got an answer from one of [...] |
| 4 | 2 | `11184` |  | 0.399 (+1.33) | 1.38 (+1.01) | +1.14 | "The Dividend Discount Model is based on the concept that the present value of a [...] |
| 5 | 3 | `134110` |  | 0.399 (+1.32) | 0.55 (+0.71) | +0.95 | So, the price-earnings ratio is price over earnings, easy enough. But obviously earnings are not [...] |

**Top 5 after reranking**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 2 | 1 | `112342` |  | 0.401 (+1.41) | 1.91 (+1.21) | +1.29 | This is called the gordon growth model (or dividend discount model). This is one way [...] |
| 4 | 2 | `11184` |  | 0.399 (+1.33) | 1.38 (+1.01) | +1.14 | "The Dividend Discount Model is based on the concept that the present value of a [...] |
| 5 | 3 | `134110` |  | 0.399 (+1.32) | 0.55 (+0.71) | +0.95 | So, the price-earnings ratio is price over earnings, easy enough. But obviously earnings are not [...] |
| 6 | 4 | `37987` |  | 0.389 (+0.84) | 0.47 (+0.68) | +0.74 | "My experience is in economics, so it may differ from an accounting or personal finance [...] |
| 1 | 5 | `453656` |  | 0.405 (+1.60) | -1.73 (-0.12) | +0.57 | you are discounting the cash used, the discount rate for cash should be whatever you [...] |

**Labelled documents**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 18 | 12 | `130695` | yes | 0.345 (-1.22) | 0.33 (+0.63) | -0.11 | Since you are trying to compare corporate bonds that have a defined coupon over the [...] |

**Verdict:**

### 16. Standardized loan options to purchase employee stock options

Query `6753`. nDCG@10: DenseOn 0.000, final 0.000, perfect order of the top 20 1.000.

**Top 5 before reranking (DenseOn)**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 2 | `76556` |  | 0.449 (+2.47) | -0.64 (+0.41) | +1.24 | Stuff I wish I had known, based on having done the following: Obtained employment at [...] |
| 2 | 3 | `530410` |  | 0.443 (+2.26) | -0.66 (+0.40) | +1.15 | For the employee, this is an identical tax situation to an at-the-money option purchase. They're [...] |
| 3 | 10 | `408058` |  | 0.418 (+1.25) | -2.62 (-0.75) | +0.05 | The advice you were given in the other question was don't do it. The math [...] |
| 4 | 5 | `220147` |  | 0.414 (+1.08) | -0.98 (+0.21) | +0.56 | Options granted by an employer to an employee are generally different that the standardized options [...] |
| 5 | 8 | `248393` |  | 0.407 (+0.81) | -1.94 (-0.35) | +0.11 | ISOs (incentive stock options) can be closed out in a cashless transaction. Say the first [...] |

**Top 5 after reranking**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 8 | 1 | `12899` |  | 0.383 (-0.15) | 2.51 (+2.25) | +1.29 | Full disclosure: I’m an intern for EquityZen, so I’m familiar with this space but can [...] |
| 1 | 2 | `76556` |  | 0.449 (+2.47) | -0.64 (+0.41) | +1.24 | Stuff I wish I had known, based on having done the following: Obtained employment at [...] |
| 2 | 3 | `530410` |  | 0.443 (+2.26) | -0.66 (+0.40) | +1.15 | For the employee, this is an identical tax situation to an at-the-money option purchase. They're [...] |
| 13 | 4 | `143655` |  | 0.371 (-0.63) | 1.50 (+1.66) | +0.75 | "An option is a financial instrument instrument that gives you the right, but not the [...] |
| 4 | 5 | `220147` |  | 0.414 (+1.08) | -0.98 (+0.21) | +0.56 | Options granted by an employer to an employee are generally different that the standardized options [...] |

**Labelled documents**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 12 | 11 | `259072` | yes | 0.372 (-0.60) | -1.07 (+0.16) | -0.14 | What you want is a cashless transaction. It's part of the normal process. My employer [...] |

**Verdict:**

### 17. Investing using leverage

Query `7703`. nDCG@10: DenseOn 0.000, final 0.000, perfect order of the top 20 0.613.

**Top 5 before reranking (DenseOn)**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 1 | `419138` |  | 0.480 (+2.31) | 5.08 (+1.74) | +1.97 | Leverage is when you borrow in order to invest. Mind you, most people aren't going [...] |
| 2 | 2 | `582161` |  | 0.478 (+2.19) | 4.69 (+1.47) | +1.76 | "As others have pointed out, leveraged investing is investing borrowed money. To do so, you [...] |
| 3 | 4 | `317399` |  | 0.464 (+1.43) | 4.18 (+1.13) | +1.25 | The major drawback to borrowing to invest (i.e. using leverage) is that your return on [...] |
| 4 | 6 | `430689` |  | 0.457 (+1.04) | 2.37 (-0.11) | +0.35 | Sure, you'd make an \$8.33 during that first month with little extra risk. Sounds like [...] |
| 5 | 7 | `101343` |  | 0.452 (+0.76) | 2.05 (-0.33) | +0.10 | "If you don't use leverage you can't lose more than you invested because you ""play"" [...] |

**Top 5 after reranking**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 1 | `419138` |  | 0.480 (+2.31) | 5.08 (+1.74) | +1.97 | Leverage is when you borrow in order to invest. Mind you, most people aren't going [...] |
| 2 | 2 | `582161` |  | 0.478 (+2.19) | 4.69 (+1.47) | +1.76 | "As others have pointed out, leveraged investing is investing borrowed money. To do so, you [...] |
| 7 | 3 | `543811` |  | 0.437 (-0.01) | 5.87 (+2.28) | +1.37 | "I think to some extent you may be confusing the terms margin and leverage. From [...] |
| 3 | 4 | `317399` |  | 0.464 (+1.43) | 4.18 (+1.13) | +1.25 | The major drawback to borrowing to invest (i.e. using leverage) is that your return on [...] |
| 6 | 5 | `427300` |  | 0.443 (+0.33) | 3.59 (+0.73) | +0.57 | I think you may be confused on terminology here. Financial leverage is debt that you [...] |

**Labelled documents**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 18 | 16 | `552496` | yes | 0.421 (-0.87) | 1.53 (-0.69) | -0.76 | "Step 2 is wrong. Leverage is NOT necessary. It increases possible gain, but increases risk [...] |
| 33 | 33 | `598993` | yes | 0.397 | - | - | Let's do a real example of leverage on the SPY. Imagine you have \$20K today [...] |

**Verdict:**

### 18. Limiting Fees for Monthly Contributions

Query `8018`. nDCG@10: DenseOn 0.000, final 0.000, perfect order of the top 20 1.000.

**Top 5 before reranking (DenseOn)**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 3 | `574487` |  | 0.384 (+3.04) | -1.71 (-0.49) | +0.92 | 2014 Limit: \$2,500 Notes 2014 Limit: \$3,300 individual, \$6,550 family Notes 2014 Limit: \$5,000 Notes [...] |
| 2 | 6 | `346770` |  | 0.349 (+1.17) | -0.72 (-0.06) | +0.44 | Your best bet is to remove the excess contribution. Your broker should have forms to [...] |
| 3 | 10 | `103120` |  | 0.346 (+1.01) | -0.78 (-0.08) | +0.35 | Your best bet is to use a payment processor that charges ONLY a fixed monthly [...] |
| 4 | 2 | `464381` |  | 0.342 (+0.81) | 2.48 (+1.33) | +1.12 | "In many cases the expenses are not pulled out on a specific day, so this [...] |
| 5 | 1 | `287781` |  | 0.338 (+0.59) | 4.03 (+2.00) | +1.44 | Considering the combined accounts you're contributing \$100 per month and they want \$100 per year [...] |

**Top 5 after reranking**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 5 | 1 | `287781` |  | 0.338 (+0.59) | 4.03 (+2.00) | +1.44 | Considering the combined accounts you're contributing \$100 per month and they want \$100 per year [...] |
| 4 | 2 | `464381` |  | 0.342 (+0.81) | 2.48 (+1.33) | +1.12 | "In many cases the expenses are not pulled out on a specific day, so this [...] |
| 1 | 3 | `574487` |  | 0.384 (+3.04) | -1.71 (-0.49) | +0.92 | 2014 Limit: \$2,500 Notes 2014 Limit: \$3,300 individual, \$6,550 family Notes 2014 Limit: \$5,000 Notes [...] |
| 10 | 4 | `177303` |  | 0.326 (-0.08) | 1.97 (+1.11) | +0.63 | "My gym has a habit of randomly increasing our monthly payment with a \$20 ""Special [...] |
| 7 | 5 | `195637` |  | 0.334 (+0.38) | 1.09 (+0.73) | +0.59 | In addition to the normal limits, A Solo 401(k) allows you to contribute up to [...] |

**Labelled documents**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 12 | 14 | `568978` | yes | 0.320 (-0.37) | -1.99 (-0.61) | -0.51 | First off, I think you are on the right path not paying 3% to a [...] |

**Verdict:**

### 19. Stock sale cost basis calculations for 2013, now that rules changed, is FIFO or another method the smartest financially?

Query `8803`. nDCG@10: DenseOn 0.000, final 0.000, perfect order of the top 20 0.613.

**Top 5 before reranking (DenseOn)**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 1 | `414636` |  | 0.447 (+2.06) | 8.31 (+1.64) | +1.81 | In the US you specify explicitly what stocks you're selling. Brokers now are required to [...] |
| 2 | 2 | `366560` |  | 0.446 (+2.06) | 5.12 (+0.77) | +1.28 | Your question is missing too much to be answered directly. Instead - here are some [...] |
| 3 | 3 | `456749` |  | 0.416 (+1.03) | 7.09 (+1.31) | +1.20 | The default is FIFO: first in - first out. Unless you specifically instruct the brokerage [...] |
| 4 | 5 | `111615` |  | 0.415 (+1.00) | 4.55 (+0.61) | +0.76 | "According to the following article the answer is ""first-in, first-out"": http://smallbusiness.chron.com/calculate-cost-basis-stock-multiple-purchases-21588.html According to the following [...] |
| 5 | 4 | `430718` |  | 0.407 (+0.74) | 5.79 (+0.95) | +0.86 | "According to the IRS, you must have written confirmation from your broker ""or other agent"" [...] |

**Top 5 after reranking**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 1 | `414636` |  | 0.447 (+2.06) | 8.31 (+1.64) | +1.81 | In the US you specify explicitly what stocks you're selling. Brokers now are required to [...] |
| 2 | 2 | `366560` |  | 0.446 (+2.06) | 5.12 (+0.77) | +1.28 | Your question is missing too much to be answered directly. Instead - here are some [...] |
| 3 | 3 | `456749` |  | 0.416 (+1.03) | 7.09 (+1.31) | +1.20 | The default is FIFO: first in - first out. Unless you specifically instruct the brokerage [...] |
| 5 | 4 | `430718` |  | 0.407 (+0.74) | 5.79 (+0.95) | +0.86 | "According to the IRS, you must have written confirmation from your broker ""or other agent"" [...] |
| 4 | 5 | `111615` |  | 0.415 (+1.00) | 4.55 (+0.61) | +0.76 | "According to the following article the answer is ""first-in, first-out"": http://smallbusiness.chron.com/calculate-cost-basis-stock-multiple-purchases-21588.html According to the following [...] |

**Labelled documents**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 12 | 12 | `335375` | yes | 0.373 (-0.41) | 2.73 (+0.11) | -0.10 | "Once again I offer some sage advice - ""Don't let the tax tail wag the [...] |
| 23 | 23 | `322284` | yes | 0.342 | - | - | "You have to calculate the total value of all shares and then ask yourself ""Would [...] |

**Verdict:**

### 20. How does leverage work?

Query `9356`. nDCG@10: DenseOn 0.000, final 0.000, perfect order of the top 20 0.613.

**Top 5 before reranking (DenseOn)**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 1 | `419138` |  | 0.443 (+2.29) | 3.42 (+1.19) | +1.63 | Leverage is when you borrow in order to invest. Mind you, most people aren't going [...] |
| 2 | 6 | `329923` |  | 0.411 (+1.27) | 1.00 (-0.07) | +0.47 | What I meant by leverage was not borrowing money in order to buy more. What [...] |
| 3 | 5 | `103362` |  | 0.408 (+1.16) | 2.20 (+0.55) | +0.80 | Levarge in simple terms is how of your own money to how much of borrowed [...] |
| 4 | 3 | `469125` |  | 0.406 (+1.09) | 3.48 (+1.22) | +1.17 | Leverage increase returns, but also risks, ie, the least you can pay, the greater the [...] |
| 5 | 4 | `286141` |  | 0.405 (+1.08) | 2.72 (+0.83) | +0.93 | This would clear out a lot more. 1) Leverage is the act of taking on [...] |

**Top 5 after reranking**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 1 | 1 | `419138` |  | 0.443 (+2.29) | 3.42 (+1.19) | +1.63 | Leverage is when you borrow in order to invest. Mind you, most people aren't going [...] |
| 6 | 2 | `543811` |  | 0.399 (+0.86) | 3.95 (+1.47) | +1.23 | "I think to some extent you may be confusing the terms margin and leverage. From [...] |
| 4 | 3 | `469125` |  | 0.406 (+1.09) | 3.48 (+1.22) | +1.17 | Leverage increase returns, but also risks, ie, the least you can pay, the greater the [...] |
| 5 | 4 | `286141` |  | 0.405 (+1.08) | 2.72 (+0.83) | +0.93 | This would clear out a lot more. 1) Leverage is the act of taking on [...] |
| 3 | 5 | `103362` |  | 0.408 (+1.16) | 2.20 (+0.55) | +0.80 | Levarge in simple terms is how of your own money to how much of borrowed [...] |

**Labelled documents**

| Rank before | Rank after | Document | Labelled | DenseOn (z) | Qwen (z) | Final | Text |
|---|---|---|---|---|---|---|---|
| 18 | 15 | `229026` | yes | 0.337 (-1.12) | 0.70 (-0.22) | -0.58 | "For sake of simplicity, say the Euro is trading at \$1.25. You have leveraged control [...] |
| 40 | 40 | `74369` | yes | 0.310 | - | - | "JoeTaxpayer's answer adequately explained leverage and some of your risks. Your risks also include: The [...] |

**Verdict:**
