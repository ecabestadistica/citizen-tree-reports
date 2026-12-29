# Data

The raw data are not included because of their size and because they belong to their publishers. Download them and place them in these folders with these names. All of them are public except the Madrid technical record.

## data/madrid/

From the open data portal of Madrid City Council, https://datos.madrid.es

| File | Dataset | Used for |
|---|---|---|
| `300761-8-arbolado-especies-madrid.csv` | Arbolado en parques y zonas verdes de Madrid (detalle), dataset 300761 | Tree inventory |
| `212411-22-madrid-avisa-csv-2023.csv` | Madrid Avisa, avisos ciudadanos tramitados, dataset 212411, year 2023 | Citizen reports |
| `212411-19-madrid-avisa-csv-2024.csv` | Same dataset, year 2024 | Citizen reports |
| `212411-45-madrid-avisa-csv-2025.csv` | Same dataset, year 2025 | Citizen reports |
| `212411-0-madrid-avisa-csv.csv` | Same dataset, year 2026, downloaded on 9 October 2026 (it then covered up to 7 October 2026) | Citizen reports |
| `300142-1-poda-arbolado-plan2025-2026.csv` | Planes de gestión del arbolado, pruning plan 2025 to 2026, dataset 300142 | Pruning plan (Section 5.8) |

The Madrid Avisa file of the current year is updated continuously, so a later download contains more months. The model uses reports from January to September of every year, which the scripts select by date, so a later download of the 2026 file should give practically the same results unless the publisher revises earlier records.

`madrid_districts.json` is included. It contains the district boundaries of dataset 300497 (Distritos municipales de Madrid), converted from the shapefile, and is used only to draw Figure 5.

The technical record with vitality and health status (`ARBOLADO_DETALLE_12_1_26.xlsx`) is not public and is not included. It was provided by Madrid City Council upon request. The scripts that use it (`madrid/technical_record_pkl.py`, `madrid/technical_record.py` and `madrid/technical_record_by_report_type.py`) are skipped when the file is absent, and the aggregated results that it produced are in `results/original/technical_record*.json`.

## data/new_york/

From NYC Open Data, https://data.cityofnewyork.us, Forestry Management System (ForMS 2.0) of NYC Parks, downloaded on 10 October 2026. Each table can be exported as CSV from its page.

| File | Dataset |
|---|---|
| `Forestry_Tree_Points_20261010.csv` | Forestry Tree Points (hn5i-inap) |
| `Forestry_Inspections_20261010.csv` | Forestry Inspections (4pt5-3vv4) |
| `Forestry_Risk_Assessments_20261010.csv` | Forestry Risk Assessments |
| `Forestry_Work_Orders_20261010.csv` | Forestry Work Orders |
| `Forestry_Service_Requests_20261010.csv` | Forestry Service Requests (mu46-p9is) |

These tables are updated continuously, so a later download will contain more records and can change the results slightly. The scripts read the file names above, so rename the downloaded files accordingly.

The analysis of the triage of requests (`new_york/triage_311.py`) does not need a file. It sends aggregated queries to the public API of the NYC 311 Service Requests dataset (erm2-nwe9) and needs an internet connection.

## data/utd/

From the Urban Tree Database (McPherson, van Doorn and Peper, 2016), Forest Service Research Data Archive, https://doi.org/10.2737/RDS-2016-0005

- `TS3_Raw_tree_data.csv`, used to calibrate tree growth in the simulator.
