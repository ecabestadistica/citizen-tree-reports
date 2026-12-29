"""Triage of the 311 reports about trees in New York.
1) From the general 311 dataset (NYC Open Data, erm2-nwe9) counts the reports about the condition of the tree (Damaged Tree, Dead/Dying Tree,
   Overgrown Tree/Branches) by year and classifies the 2025 resolutions as inspected or visited, closed for administrative reasons
   (jurisdiction, insufficient information, utility companies) and pending or without a resolution.
2) From the ForMS inspections counts the reports linked to a tree by year and the tree condition recorded by the inspector in 2025.
Only aggregated queries to the public API, without personal data."""
import os as _os, sys as _sys, json, urllib.parse, urllib.request
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from paths import DATA_NY, RESULTS
import pandas as pd
API = 'https://data.cityofnewyork.us/resource/erm2-nwe9.json?'
TYPES = "('Damaged Tree','Dead/Dying Tree','Overgrown Tree/Branches')"
def q(**kw):
    return json.load(urllib.request.urlopen(API + urllib.parse.urlencode({'$' + k: v for k, v in kw.items()}), timeout=300))
cnt = q(select='complaint_type, date_extract_y(created_date) as y, count(*) as n',
        where=f"created_date between '2020-01-01T00:00:00' and '2025-12-31T23:59:59' and complaint_type in {TYPES}", group='complaint_type, y', limit=500)
by_year = pd.DataFrame(cnt).astype({'n': int}).groupby('y').n.sum().to_dict()
res = q(select='resolution_description, count(*) as n', where=f"created_date between '2025-01-01T00:00:00' and '2025-12-31T23:59:59' and complaint_type in {TYPES}",
        group='resolution_description', limit=1000)
cat = {'inspected': 0, 'administrative': 0, 'pending_or_empty': 0, 'other': 0}
for x in res:
    r = (x.get('resolution_description') or '').lower(); n = int(x['n'])
    if r == '' or 'will visit the location' in r: k = 'pending_or_empty'
    elif ('jurisdiction' in r and 'inspected' not in r) or 'sufficient location' in r or 'phone or cable' in r or 'could not find the location' in r or 'informed the responsible' in r: k = 'administrative'
    elif any(s in r for s in ['performed the work', 'inspected', 'visited', 'work order', 'pruning cycle', 'priority category', 'make the site safe']): k = 'inspected'
    else: k = 'other'
    cat[k] += n
i = pd.read_csv(DATA_NY + 'Forestry_Inspections_20261010.csv', low_memory=False, usecols=['ServiceRequestGlobalID', 'TreePointGlobalID', 'InspectionDate', 'InspectionTPCondition'])
i['y'] = pd.to_datetime(i.InspectionDate, errors='coerce', format='%m/%d/%Y %I:%M:%S %p').dt.year
sr = i[i.ServiceRequestGlobalID.notna() & i.TreePointGlobalID.notna()]
OUT = dict(reports_311_tree_condition_by_year={str(k): int(v) for k, v in by_year.items()},
           resolutions_2025={k: [v, round(100 * v / sum(cat.values()), 1)] for k, v in cat.items()},
           reports_linked_to_tree_by_year={str(int(k)): int(v) for k, v in sr.groupby('y').ServiceRequestGlobalID.nunique().loc[2020:2025].items()},
           tree_condition_report_inspection_2025=sr[sr.y == 2025].InspectionTPCondition.value_counts(normalize=True).round(3).to_dict())
print(json.dumps(OUT, indent=1))
json.dump(OUT, open(RESULTS + 'triage_311.json', 'w'), indent=1)
