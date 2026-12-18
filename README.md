# The Black and White Mortgage Denial Gap, 2007 to 2025: Tracking, Drivers and Forecasts

This project measures how much more often Black applicants are denied home purchase mortgages than comparable White applicants, how that gap moved from 2007 to 2025, what local and national credit conditions move it, and how well it can be forecast one year ahead. It uses 19 years of HMDA loan application records (about 56 million decided applications) together with FRED, FHFA and Federal Reserve data.

## Key findings

1. **The gap is large and persistent.** In 2025, Black applicants were denied at 16.5% and non Hispanic White applicants at 6.0%, a ratio of 2.7. Comparing applicants at the same lender, in the same county, with similar income and loan size, the Black denial gap was 11.4 points in 2007, fell to 5.9 points by 2019, and rose again to 6.9 points in 2025.
2. **It survives detailed underwriting controls.** From 2018, when HMDA reports debt to income and loan to value ratios, adding both still leaves a gap of 4.0 to 5.1 points, and it has risen since 2021 (4.0 in 2021, 5.1 in 2025).
3. **It appears almost everywhere.** Estimated metro by metro, the adjusted gap is positive in 99.9% of 2,066 metro years and statistically significant in 94.6%.
4. **Tight credit and flat house prices widen it.** Within the same area over time, a 1 point rise in the White denial rate goes with a 0.24 to 0.29 point rise in the Black gap, so tightening falls more than proportionally on Black applicants. One extra point of house price growth narrows the gap by 0.04 to 0.07 points. Local unemployment has no clear effect once area and year are held fixed.
5. **Every other variable public HMDA reports explains little of it.** Adding home value, loan terms, applicant age (a proxy for first time buyers), sex, co-applicant, broker or direct application, preapproval, underwriting system and credit score model, and then comparing applicants in the same census tract, leaves 79% of the gap in 2018 and 88% in 2025. With all controls the gap still rises, from 3.9 points in 2018 to 4.6 points in 2025.
6. **Interest rates and lender tightening matter more than inflation or growth.** Over 2007 to 2025, allowing for the downward trend, the national gap rises about 0.6 points for each 1 point rise in the 30 year mortgage rate and moves with the share of banks tightening mortgage standards. Inflation shows only a weak link (core PCE, p = 0.05; CPI, p = 0.10), and real GDP and income growth show none, nationally or within states.
7. **Its own history is the best forecast.** In rolling one year ahead forecasts for 2014 to 2025, a simple 3 year average beat models that add economic drivers. About half of the year to year movement in a metro's estimated gap is sampling noise, so averaging pays and extra predictors overfit.

![National gap](results/figures/fig1_national_gaps.png)

**Figure 1.** Raw gap and adjusted gaps, Black minus non Hispanic White denial rate. Bands are 95% confidence intervals with standard errors clustered by lender.

![Denial rates](results/figures/fig2_denial_rates.png)

**Figure 2.** Share of decided home purchase applications denied, by group. Denial rates halved or more for every group, but the Black to White ratio is now higher than in 2007.

![Metro gaps](results/figures/fig3_metro_gaps.png)

**Figure 3.** Distribution of adjusted gaps across metros (CBSAs with at least 300 Black and 300 White decided applications in the year).

![Robustness](results/figures/fig4_robustness.png)

**Figure 4.** Adjusted Black gap, 2018 to 2025, as more variables are added. Every line uses the same applicants.

![Drivers](results/figures/fig5_drivers.png)

**Figure 5.** Panel regressions of area gaps on local conditions with area and year fixed effects, weighted by inverse sampling variance; 95% confidence intervals clustered by area.

![Macro](results/figures/fig6_macro.png)

**Figure 6.** The national adjusted gap next to inflation, interest rates and the share of banks tightening mortgage standards, 2007 to 2025.

![Forecasts](results/figures/fig7_forecasts.png)

**Figure 7.** (a) One year ahead forecasts of metro gaps averaged with weights equal to Black application counts. (b) Root mean squared error over 1,341 metro year forecasts.

## Data

| Source | Use |
|---|---|
| HMDA 2007 to 2017, CFPB historic nationwide "all records" files | Applications and decisions |
| HMDA 2018 to 2025, FFIEC Data Browser API, by state | Applications, decisions, DTI and LTV |
| FRED: 30 year mortgage rate, unemployment, fed funds, FHFA state and US house price indexes, state unemployment | Credit and economic conditions |
| Federal Reserve Senior Loan Officer Survey (via FRED) | Net share of banks tightening mortgage standards |
| Census 2023 CBSA delineation file | County to metro mapping |

**Sample.** Home purchase loans for site built 1 to 4 unit homes, first lien, owner occupied, that reached a decision: originated, approved but not accepted, or denied. All loan types (conventional, FHA, VA, USDA). From 2018, business purpose, reverse and open end loans are excluded.

**Groups.** Mutually exclusive: non Hispanic single race Black, non Hispanic single race White, and Hispanic of any race (a secondary comparison).

**Validation.** For 2023 conventional loans, this project's denial rates are 5.8% for White applicants (FFIEC published 5.8%) and 16.0% for Black applicants (FFIEC 16.6%; FFIEC's Black category also includes Hispanic Black applicants).

## Methods

**Adjusted gap.** A linear probability model of denial on Black and Hispanic indicators, estimated separately each year:

```
denied ~ black + hisp | lender + county + income bin + loan to income bin + loan type
```

Income and loan to income enter as 20 quantile bins within each year. The full model (2018 onward) also absorbs reported debt to income categories and 10 loan to value bins. Standard errors are clustered by lender. The coefficient on `black` is the gap in denial probability between Black and White applicants who apply to the same lender, in the same county, with similar income and loan size. It is a measure of disparity, not by itself proof of discrimination: public HMDA does not include credit scores, and lenders also weigh credit history, assets and documentation.

**Area gaps.** The same model is fitted within each state and each metro every year, keeping area years with at least 300 Black and 300 White decided applications (34 to 43 states and 75 to 144 metros a year).

**Drivers.** Area gaps are regressed on state unemployment, state house price growth and the area's White denial rate, with area and year fixed effects. Metros take the drivers of the state holding most of their counties. A national model replaces year effects with the mortgage rate and a linear trend.

**Robustness ladder (2018 to 2025).** A second extract keeps every applicant, loan, application and neighborhood field public HMDA reports. Starting from the full model, controls are added in groups: (2) property value, loan term, conforming or jumbo, non amortizing features; (3) applicant age, sex, co-applicant; (4) broker or direct application, preapproval, automated underwriting system, credit score model; (5) tract income relative to the metro, age of housing, tract minority share; (6) step 4 controls with census tract fixed effects in place of county. Missing values form their own category, so every step uses the same applicants. Steps 5 and 6 compare applicants within similar or the same neighborhoods; if lenders treat minority neighborhoods differently, these steps absorb part of the disparity and so are a conservative lower bound.

| Year | Full model | + loan | + borrower | + application | + area | Same tract |
|---|---|---|---|---|---|---|
| 2018 | 4.94 | 4.83 | 4.52 | 4.23 | 4.09 | 3.91 |
| 2021 | 4.12 | 4.08 | 3.87 | 3.60 | 3.51 | 3.36 |
| 2023 | 4.94 | 4.88 | 4.58 | 4.41 | 4.39 | 4.23 |
| 2025 | 5.27 | 5.22 | 4.96 | 4.82 | 4.81 | 4.63 |

Variables decided with or after the outcome are excluded: interest rate, fees, denial reasons, and "initially payable to the institution," which lenders report as not applicable for loans not made (91% of 2018 applications coded that way were denied). Including that field would cut the 2018 gap by about 1.4 points through the outcome itself.

**Broader economy.** Fifteen national series from FRED (CPI, core CPI, PCE and core PCE inflation; real GDP, real disposable income and real median household income growth; consumer sentiment; the 10 year minus 2 year Treasury spread; bank mortgage delinquency; the mortgage rate, federal funds rate, unemployment, house price growth and lender tightening) are compared with the national gap two ways: correlations in levels and in year over year changes, and a regression of the gap on each variable plus a linear trend, with Newey West standard errors. With 19 years, variables are tested one at a time; rates, inflation and tightening moved together after 2021, so their effects cannot be fully separated, and with 15 tests about one could pass at the 5% level by chance. State real per capita income growth and real GDP growth are added to the area panel with area and year effects.

| Variable (national, with trend) | Change in gap per unit | p value |
|---|---|---|
| 30 year mortgage rate (per point) | +0.57 | below 0.001 |
| Federal funds rate (per point) | +0.39 | below 0.001 |
| Banks tightening standards (per 10 points net) | +0.35 | below 0.001 |
| 10 year minus 2 year spread (per point) | -0.66 | 0.003 |
| Core PCE inflation (per point) | +0.49 | 0.05 |
| CPI inflation (per point) | +0.23 | 0.10 |
| Real GDP growth (per point) | -0.05 | 0.46 |
| State real income growth (panel, per point) | -0.03 | 0.39 (metros) |

**Forecasts.** For each year from 2014 to 2025, models are trained only on earlier years and use only information available at the end of the prior year. Benchmarks are last year's value and the 3 year average; the models are a weighted linear panel model and gradient boosting (scikit learn) using lagged gaps, the national gap, the White denial rate, unemployment, house price growth and the mortgage rate. Accuracy is weighted by Black application counts, and Diebold Mariano style tests compare each model with last year's value.

| Model | Metro RMSE (pts) | Better than last year's value? |
|---|---|---|
| 3 year average | 1.26 | Yes across metros (p < 0.001); not significant across the 12 test years (p = 0.15) |
| Gradient boosting | 1.31 | Yes across metros (p < 0.001); not across years (p = 0.78) |
| Last year's value | 1.34 | Benchmark |
| Linear panel with drivers | 1.58 | No; unstable |

## Repository layout

```
src/
  config.py              paths, years, URLs, sample settings
  download_historic.py   HMDA 2007 to 2017 (CFPB), filtered to the sample, resumable
  download_recent.py     HMDA 2018 to 2025 (FFIEC Data Browser), by state, resumable
  extract_common.py      group coding shared by both downloaders
  download_drivers.py    FRED series and the Census CBSA file
  build_drivers.py       yearly state and national driver tables, county to metro map
  hmda_load.py           loads one year and builds the model variables
  estimate_national.py   raw denial rates, validation, national adjusted gaps
  estimate_areas.py      adjusted gaps by state and metro
  driver_regressions.py  panel regressions and national correlations
  forecast.py            rolling origin forecasts and accuracy tests
  download_recent_rich.py  HMDA 2018 to 2025 with every applicant, loan and tract field
  robustness.py          robustness ladder, 2018 to 2025
  macro_drivers.py       inflation, growth, income, rates and the gap
  make_figures.py        the seven figures
tests/                   extraction checks
results/tables/          every table behind the findings and figures
results/figures/         figures
data/                    downloads and extracts (not committed)
```

## How to run

```bash
pip3 install -r requirements.txt
python3 -m src.download_historic     # 2007 to 2017, large downloads, resumes if stopped
python3 -m src.download_recent       # 2018 to 2025, by state, resumes if stopped
python3 -m src.download_drivers
python3 -m src.build_drivers
python3 -m src.estimate_national     # about 4 minutes, up to about 8 GB of memory
python3 -m src.estimate_areas        # about 6 minutes
python3 -m src.driver_regressions
python3 -m src.forecast
python3 -m src.download_recent_rich  # 2018 to 2025 again with all fields, about 2 hours
python3 -m src.robustness            # about 25 minutes
python3 -m src.macro_drivers
python3 -m src.make_figures
python3 -m pytest -q
```

The estimates in `results/` were produced with this code on Python 3.13 with pyfixest. The driver regression, forecast and figure scripts were rerun from the saved tables and reproduce them exactly.

## Limitations

* Public HMDA does not include credit scores, so part of the adjusted gap may reflect credit history differences the model cannot see. First time buyer status is not reported either; applicant age is used as a proxy from 2018.
* Before 2018, HMDA lacks debt to income, loan to value, property value and the other fields in the robustness ladder, so the long series rests on the basic model.
* Areas below the size threshold are left out, so metro results describe larger markets.
* Metro drivers come from the dominant state, not the metro itself.
* Nineteen yearly observations limit what the national time series alone can show; the panel results carry most of the evidence.

## Author

Atklit Ejigu, economist and data analyst. Questions and comments welcome.
