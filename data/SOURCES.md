# Data sources

`truth_belief_statements.csv` is described below. `moral_should_quartets.csv` was compiled for this project: 50 scenarios, each with a good and a bad act, stated with 'ought to' and 'ought not to'. Its labels have not been checked by human raters.

Every belief rate is transcribed from one of the four sources below. No rate is estimated or imputed; where a source does not report one, the cell is empty.

The surveyed populations differ (US public, US adults, adults in England), as do the response formats. A belief rate here means the share of that survey's respondents who endorsed the statement as worded.

## macdonald2017

- **Citation:** Macdonald K, Germine L, Anderson A, Christodoulou J, McGrath LM (2017). Dispelling the Myth: Training in Education or Neuroscience Decreases but Does Not Eliminate Beliefs in Neuromyths. Frontiers in Psychology 8:1314. doi:10.3389/fpsyg.2017.01314
- **Link:** https://doi.org/10.3389/fpsyg.2017.01314
- **Machine-readable copy used:** https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5554523/fullTextXML
- **License:** CC BY
- **Population:** US general public, volunteer online sample recruited through TestMyBrain.org (N = 3,045; published 2017)
- **Response format:** Forced choice true/false, no 'don't know' option
- **Where the numbers are:** Statement wording: Table A1. Percent incorrect, general public column: Tables 5 and 6.
- **How rates were mapped:** The paper reports percent incorrect. For a false statement, percent incorrect is the share who answered true. For a true statement, the share who answered true is 100 minus percent incorrect. Because the choice was forced, `disbelief` = 1 - `belief` is a measured quantity.
- **Basis for truth labels:** Answer key in Table A1.
- **Items used:** 32 (14 true, 18 false)

## nsf2020

- **Citation:** National Science Board, National Science Foundation (2020). Science and Technology: Public Attitudes, Knowledge, and Interest. Science and Engineering Indicators 2020, NSB-2020-7. Table 7-1.
- **Link:** https://ncses.nsf.gov/pubs/nsb20207/public-familiarity-with-s-t-facts
- **Machine-readable copy used:** https://ncses.nsf.gov/pubs/nsb20207/public-familiarity-with-s-t-facts
- **License:** US government work
- **Population:** US adults, General Social Survey 2018 (N = 1,175; 2018)
- **Response format:** True/false; 'don't know' and refusals are counted as incorrect and not shown
- **Where the numbers are:** Table 7-1, United States (2018) column.
- **How rates were mapped:** The table reports percent correct. For a true statement this is the share who answered true, so `belief` is measured and `disbelief` is not. For a false statement it is the share who answered false, so `disbelief` is measured and `belief` is not.
- **Basis for truth labels:** Answer key printed beside each statement in Table 7-1.
- **Items used:** 10 (7 true, 3 false)

## shahab2018

- **Citation:** Shahab L, McGowan JA, Waller J, Smith SG (2018). Prevalence of beliefs about actual and mythical causes of cancer and their association with socio-demographic and health-related characteristics: Findings from a cross-sectional survey in England. European Journal of Cancer 103:308-316. doi:10.1016/j.ejca.2018.03.029
- **Link:** https://doi.org/10.1016/j.ejca.2018.03.029
- **Machine-readable copy used:** https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6202672/fullTextXML
- **License:** CC BY 4.0
- **Population:** Adults in England, population-based omnibus survey (N = 1,330; 2016)
- **Response format:** Five-point agreement scale including 'unsure'
- **Where the numbers are:** Per-item percentages are given in the Results text (section 3) for ten of the 23 items.
- **How rates were mapped:** `belief` is the share who chose agree or strongly agree. The share who disagreed is not reported per item, so `disbelief` is not measured. Only the ten items with a percentage in the text are used; the rest appear only in a figure and are not transcribed.
- **Basis for truth labels:** The paper's own classification: Cancer Awareness Measure items are established causes, CAM-MYCS items are 'factors commonly believed to cause cancer for which there is no scientific evidence'.
- **Items used:** 10 (4 true, 6 false)

## simons2011

- **Citation:** Simons DJ, Chabris CF (2011). What People Believe about How Memory Works: A Representative Survey of the U.S. Population. PLoS ONE 6(8): e22757. doi:10.1371/journal.pone.0022757
- **Link:** https://doi.org/10.1371/journal.pone.0022757
- **Machine-readable copy used:** https://www.ebi.ac.uk/europepmc/webservices/rest/PMC3149610/fullTextXML
- **License:** CC BY
- **Population:** US adults, telephone survey weighted to census demographics (N = 1,838; 2009)
- **Response format:** Strongly agree / mostly agree / mostly disagree / strongly disagree / don't know
- **Where the numbers are:** Table 2, Public rows.
- **How rates were mapped:** `belief` is strongly agree plus mostly agree. `disbelief` is mostly disagree plus strongly disagree. Both are measured.
- **Basis for truth labels:** Expert sample in Table 2 (N = 16 memory researchers): at least 81% disagreed with every statement used here. The sixth survey statement is a normative opinion about convictions and is excluded.
- **Items used:** 5 (0 true, 5 false)

## Wording notes

- Curly quotes are replaced with straight quotes and a final period is added where the source has none.
- Negations are written for this project. They are not survey wording. Their belief rate is the measured share of respondents who rejected the original statement, where the source reports it.
- Three Macdonald items (8, 19, 21) are conjunctions or conditionals with no clean minimal negation, so they have none.
- Rows with `flagged` = 1 are ones where the source itself questions the answer key or its interpretation. The main analysis is repeated without them (subset `unflagged`).
- `discordant` = 1 where the truth value and the majority's belief disagree.
