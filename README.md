# KYC Screening Lab

Synthetic KYC onboarding data with planted red flags, a screening pipeline that has to find them, a scoring step that compares what it finds with the answer key, a machine-learning comparison and a dashboard. All people, companies, countries and sanctions entries are fictional.

Five parts:
- **Generator:** builds the fictional world and plants the red flags.
- **Screener:** finds the red flags using only the detector inputs.
- **Evaluation:** scores the screener against the answer key.
- **ML comparison:** a random-forest model compared with the rules.
- **Dashboard:** a Streamlit app that shows the results.

## Setup

Python 3.12 or 3.13 (64-bit) is recommended.

Windows (PowerShell):

```
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Mac or Linux:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

First build the test datasets:

```
foreach ($s in 101..105) { python generate.py --seed $s --out "runs/seed$s" }
```


## Run

Run these in order. Each step needs the one before it.

```
python generate.py                 # builds data/ and answer_key/
python validate_dataset.py         # audits the data against the answer key
python run_name_screening.py       # name threshold sweep
python run_ownership_tracing.py    # tracing depth sweep
python run_validation_report.py    # alert queue, injected vs detected, error taxonomy, evasion check
python run_ml_comparison.py        # machine learning against the rules
python run_holdout_evaluation.py   # settings chosen on seed 42, tested on runs/seed101 to seed105
streamlit run dashboard.py         # dashboard in the browser (Ctrl+C to stop)
python -m pytest                   # 58 unit tests 
```

Extra tools: `peek_key.py` (examples of one flag type), `dob_breakdown.py`, `run_rules_tuning.py` and `run_rules_tuning_cv.py` (tuning experiments).

The same seed in `config/config.yaml` always gives the same data. After changing the data or settings, rerun the steps and press R in the dashboard.

## Configuration (`config/config.yaml`)

All counts, rates and switches live in this file. The main settings:

| Setting | Meaning |
|---|---|
| `seed` | Random seed. Same seed gives the same dataset. |
| `n_companies`, `n_sanctions_entries` | Number of client companies (300-500) and sanctions entries (200-500). |
| `ownership_threshold_pct` | Beneficial ownership threshold (25). |
| `rates` | Share of client companies given each flag. Exact counts are planted, not coin flips. |
| `chain_depth` | Ownership chain depth ranges before and after the evasion event and the tracer cap. |
| `evasion_period` | Period from which hidden-owner chains get deeper than the tracer cap. |
| `variant_level_mix` | Mix of exact, one-change and two-change spelling variants for sanctions matches. |
| `cultures` | Name cultures and their weights: Chinese, Spanish, German, Arabic, South African. |
| `collision_max_similarity` | Clean people must score below this against every sanctions name. |
| `high_risk_mode_mix`, `mismatch_field_mix` | Where high-risk locations and document mismatches are planted. |
| `allow_multi_flag`, `multi_flag_probability` | Whether a company can carry more than one flag and how often. |
| `dob_noise` | How dates of birth are damaged: for people (complete, blank, year only, digit slip) and for the sanctions list (complete, year only). Planted matches get the damage in exact proportions. |
| `lookalike_dob_mix` | A look-alike's date of birth: far, same year or one digit slip from the sanctioned date. |
| `harmless_holdings` | Ordinary holding structures on clean clients: share, number of stacked levels and share of the client held (20 to 90%). Nobody behind them exceeds 20%. |

## Screener settings (`screener/settings.py`)

| Setting | Meaning |
|---|---|
| `NAME_THRESHOLD` | Name score needed when the date of birth matches exactly (60). |
| `DOB_STEP` | Extra name score needed for each weaker level of date-of-birth evidence (10). |
| `OWNERSHIP_THRESHOLD` | Beneficial ownership threshold, in percent (25). |
| `DEPTH_CAP` | Number of ownership links the tracer follows above a client (4). |

## What the detector gets (`data/`)

| File | Columns |
|---|---|
| `persons.csv` | person_id, full_name, date_of_birth, country |
| `companies.csv` | company_id, name, registration_number, country_of_registration, period, is_client |
| `directors.csv` | company_id, person_id |
| `ownership_links.csv` | owner_type (person or company), owner_id, owned_company_id, pct |
| `documents.csv` | document_id, company_id, doc_type (application or certificate), registration_number, address |
| `sanctions_list.csv` | sanction_id, full_name, date_of_birth, country |
| `high_risk_countries.csv` | country |

Notes:
- `is_client` is True for the 400 onboarded companies. Holding companies in ownership chains are listed too (they carry a country) but are not clients and have no directors or documents. Screen clients only.
- `period` is the onboarding week (1 to 52).
- Each company's ownership adds up to 100% and chains never loop.
- IDs and registration numbers use obviously fictional formats (`PE-`, `CO-`, `SL-`, `FAKE-XXX-`).

## The answer key (`answer_key/answer_key.csv`)

Kept in its own folder. **The detector must never read it.** It is used only to score the detector.

One row per planted case. The flag type is a value in the `flag_type` column.

| Column | Meaning |
|---|---|
| key_id | Row ID |
| company_id | Client company the case belongs to |
| flag_type | `sanctions_match`, `hidden_owner`, `document_mismatch`, `high_risk_location`, `look_alike`, `near_miss_chain` |
| is_red_flag | False for traps: look-alikes and near-misses should NOT be flagged |
| person_id | The person involved (empty for company-level flags) |
| details | JSON with specifics: variant level, effective stake, chain depth and path, country, changed field and so on |

Flag definitions follow the sponsor spec:
- **Sanctions match:** a director or owner whose name is an exact or spelling-variant match to a sanctions entry. Date of birth is copied from the sanctioned person.
- **Hidden owner:** a person with 25% or more in total through a chain of companies, not declared as an owner.
- **Document mismatch:** application and certificate disagree on registration number or address.
- **High-risk location:** a company anywhere in the ownership chain (the client or a holding company) is registered in a listed country.
- **Look-alike (trap):** an innocent person with a similar name and a different date of birth.
- **Near-miss chain (trap):** a chain whose person ends up between 15% and 22%, below the threshold.

Depth means the number of ownership links from the person to the client. A direct owner is depth 1.

## How the generator works

1. Load and validate the config. Each part gets its own random stream from the seed.
2. Build clean companies: people, directors, declared direct owners (100%) and two matching documents.
3. Build the sanctions list. Re-roll any clean person whose cleaned name scores 90 or more against it (the same cleaning method the screener uses).
4. Plant sanctions matches and look-alikes (exact counts, random owner or director).
5. Plant hidden owners and near-misses by building chains backwards from a target stake.
6. Plant high-risk locations.
7. Plant document mismatches last, so earlier steps cannot overwrite them.
8. Add harmless holding structures to some clean clients.
9. Damage dates of birth (blank, year only, digit slip), with exact proportions on the planted matches.
10. Write the data and the answer key.

## The screener and the evaluation

The screener reads only `data/`. It never reads the answer key. A test checks this.

- **Sanctions:** names are cleaned and compared with each sanctions entry. The date of birth is graded as exact, consistent, missing or contradicting. The weaker the date evidence, the higher the name score needed.
- **Hidden owners:** ownership links become a NetworkX graph. From each client the tracer multiplies percentages along each path, adds the paths for each person and alerts on a person at 25% or more who is not a declared owner.
- **Document mismatch:** the application and the certificate are compared on registration number and address.
- **High-risk location:** any company in the chain, up to the depth cap, registered in a listed country.
- **Untraceable structure:** a client whose chain runs beyond the depth cap is flagged for review. This is the evasion signal.

Every alert has a plain-language reason. The `evaluation/` code is the only code that reads the answer key. Results are saved in `outputs/` (alert queue, validation tables, error taxonomy, evasion check, threshold sweep, ML comparison).

## Dashboard

`streamlit run dashboard.py` opens a local page with six tabs: overview with headline numbers, name-threshold trade-off, evasion event, ownership chain view, rules against ML and the alert queue. It reads the files in `outputs/`.

## Validation (seed 42, shipped config)

| Flag | Planted | Alerts | Correct | Recall | Precision |
|---|---|---|---|---|---|
| Sanctions match | 48 | 78 | 46 | 0.958 | 0.590 |
| Hidden owner | 40 | 22 | 22 | 0.550 | 1.000 |
| Document mismatch | 32 | 32 | 32 | 1.000 | 1.000 |
| High-risk location | 28 | 28 | 28 | 1.000 | 1.000 |

- Look-alikes wrongly flagged: 2 of 48. Near-miss chains wrongly flagged: 0 of 20.
- Hidden owners: 22 of 22 up to depth 4, 0 of 18 from the evasion period (period 27). The untraceable-structure signal flagged all 28 deep chains in the same period.
- Document mismatch and high-risk location are within 2 points of the planted rate. Sanctions and hidden owner are not.

## limitations

- **Small name lists.** 326 clean people were re-rolled to avoid close matches with the sanctions list, so clean people never closely resemble a sanctions name.
- **Small samples.** 28 to 48 cases per flag, one random seed. One case moves recall by 2 to 4 points.
- **Settings chosen on the same data.** The rules' name threshold and date-of-birth step were chosen by looking at these same companies.
- **Harmless holdings stay within the depth cap,** so a chain deeper than the cap still points to a planted case.
- **Clean chains.** No missing links or percentages. Control through voting rights or board seats is not modelled.
- **One evasion pattern** (deeper chains). Heavier spelling changes and split stakes are not implemented.

## Project structure

```
config/config.yaml        generator settings
generator/                generator code
screener/                 detector code (reads data/ only) and settings.py
evaluation/               scoring code (the only code that reads the answer key)
shared/                   name cleaning used by both the generator and the screener
tests/                    unit tests
generate.py, validate_dataset.py, run_*.py, peek_key.py, dob_breakdown.py
dashboard.py, dashboard_helpers.py
data/                     detector inputs (generated)
answer_key/               scoring key (generated, never read by the detector)
outputs/                  alert queue and result tables (generated)
```
```