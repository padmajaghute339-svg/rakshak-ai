# Dataset Card — UK DfT STATS19 (2023)

## Source & Provenance
- **Dataset:** Official UK Department for Transport (DfT) STATS19 Road Casualty Statistics (2023)
- **Collision CSV:** `https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-collision-2023.csv`
- **Vehicle CSV:** `https://data.dft.gov.uk/road-accidents-safety-data/dft-road-casualty-statistics-vehicle-2023.csv`
- **License:** Open Government Licence v3.0 (OGL)
- **Geographic Coverage:** Real GPS coordinates (`latitude`, `longitude`, WGS84 / EPSG:4326) across England, Wales, and Scotland. Zero synthetic or fabricated coordinates are used.

## Leakage Prevention Audit
To ensure genuine pre-outcome severity prediction, post-accident fields are explicitly excluded from all ML and Deep Learning feature matrices:
- `number_of_casualties` (retained strictly for descriptive analytics)
- `did_police_officer_attend_scene_of_accident`
- `enhanced_severity_collision`
- `collision_injury_based`
- `collision_adjusted_severity_serious`
- `collision_adjusted_severity_slight`

## Limitations & Ethical Interpretation
- Severity classification is heavily imbalanced (`Slight` > `Serious` > `Fatal`).
- SHAP explanations measure **statistical feature attribution within the model**, NOT physical causation.
