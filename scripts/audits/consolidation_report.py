"""Render the aggregate audit and hex records as an offline review page."""
import csv
import json
from html import escape
from pathlib import Path

root = Path("output/consolidation")


def rows(name):
    with (root / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def num(v):
    return f"{float(v):,.0f}" if v else "—"


def table(heading, body):
    head = "".join(f'<th scope="col">{escape(str(c))}</th>' for c in heading)
    cells = "".join("<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in row) + "</tr>" for row in body)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{cells}</tbody></table>"


versions = rows("overview")
assert [v["version"] for v in versions] == ["Published", "Local", "Consolidated"]
headers = ["Measure", "Public", "Local", "Combined"]
current = rows("current_by_hex")
data = {}
for v in versions:
    these = [h for h in current if h["version"] == v["version"]]
    d = {int(h["hex_id"]): [h["profile"], h["tier"], num(h["residential_units"])] for h in these}
    assert len(d) == int(v["classified"])
    data[v["version"]] = d
names = list(data)
profiles = ["Lower pressure", "Higher rents", "Amenities", "Ownership", "Abatement",
            "Structure condition", "Demolition", "Eviction filings"]
body = [[p] + [num(sum(h[0] == p for h in data[k].values())) for k in names] for p in profiles]
profile_table = table(["Profile", *headers[1:]], body)


def metrics(lines):
    return table(headers, [[lab] + [num(v[k]) for v in versions] for k, lab in lines])


elig = metrics([("grid", "Grid cells"), ("classified", "Classified"), ("homes", "Homes covered"),
                ("structure", "Structure cases"), ("abatement","Abatement cases"),
                ("filings", "Filings"), ("permits", "Permits"), ("dwellings", "Homes on permits")])
paired = metrics([("paired_k", "Profiles"), ("paired", "Paired cells"), ("moved", "Changed profile"),
                  ("higher", "Higher tier"), ("lower", "Lower tier"), ("lateral", "Within tier")])
tier_table = table(["Concern", *headers[1:]], [[t]+[num(sum(h[1] == t for h in data[k].values()))
                     for k in names] for t in ("Low","Moderate","High","Very high")])
labels = rows("forecast_labels")
observed = table(["Outcome", *headers[1:]], [
    [measure+" · "+yr+" yr"]+[num(next(d["positive"] for d in labels if
    d["outcome_id"]==key and d["horizon_years"]==yr and d["version"]==version)) for version in names]
    for key,measure in (("eviction_filings","Filings"),("residential_demolitions","Demolitions"))
    for yr in ("1","3")])
checks = {d["comparison"]: d for d in rows("current_comparisons")}
options = ["Published to Consolidated", "Local to Consolidated", "Published to Local"]
comparisons = []
for key in options:
    c = checks[key]
    comparisons.append([key.replace("Published","Public").replace("Consolidated","Combined"),
                        num(c["shared"]),num(c["changed"]),num(c["higher"]),num(c["lower"])])
matrix = table(["Comparison","Shared","Changed","Higher","Lower"], comparisons)
shapes = {int(r["hex_id"]): r["path"] for r in rows("hex_shapes")}
assert len(shapes) == int(versions[2]["grid"])
width = max(float(p.split(",")[0]) for path in shapes.values() for p in path[1:-1].split())+1
paths = "".join(f'<path data-id="{h}" d="{path}"/>' for h,path in shapes.items())
anchor = checks[options[0]]
ch = int(anchor["changed"])
n = int(anchor["shared"])
near = checks[options[1]]
intro = (f'{ch:,} of {n:,} shared hexes ({ch/n:.1%}) changed profile between the November and December maps. '
         f'The combined analysis differs from the local fit in {num(near["changed"])} of {num(near["shared"])} shared hexes.')
html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Austin displacement pressure | Three versions</title><style>
*{box-sizing:border-box}body{margin:0;background:#f4f4ef;color:#1b3239;font:16px/1.48 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1060px;padding:32px clamp(14px,4vw,42px);margin:auto}
header{border-top:5px solid #14685d;padding:20px 0 12px}small{color:#42645f;text-transform:uppercase;font-size:12px;font-weight:700;letter-spacing:.11em}
h1,h2,p{margin:0 0 .67em}h1{font:500 clamp(30px,5vw,48px)/1.06 Georgia,serif;margin-top:12px}h2{font-size:20px}
p{max-width:78ch}.cols{display:grid;grid-template-columns:1fr 1fr;gap:20px}section{padding:20px;background:#fff;border:1px solid #d8dfdc;margin-bottom:20px;border-radius:9px}
table{width:100%;border-collapse:collapse;font-size:14px;margin:8px 0 16px}th,td{text-align:right;border-bottom:1px solid #e0e8e4;padding:8px 3px}th:first-child,td:first-child{text-align:left}
th{background:#edf5f2;color:#19584e}td:last-child{font-weight:650}section p,aside,footer{font-size:14px;color:#486069}svg{width:100%;max-height:595px;background:#fbfcfb}
path{stroke:white;stroke-width:.36;fill:#e9eeed}path:hover,.chosen{stroke:#151529;stroke-width:2}
select,input{font:inherit;border:1px solid #9bb1b1;border-radius:4px;padding:6px;background:white;color:#153c48;max-width:100%}
input{width:95px}#legend{display:flex;flex-wrap:wrap;gap:10px 13px;font-size:13px;margin:14px 0}i{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:5px}
#detail{min-height:90px;background:#edf5f2;padding:12px;margin:10px 0;font-size:15px;white-space:pre-line}
@media(max-width:850px){.cols{display:block}section{padding:13px}table{font-size:clamp(11px,2.9vw,14px)}th,td{padding:7px 2px;overflow-wrap:anywhere}}
@media print{body{background:white}section{break-inside:avoid}svg{height:395px}main{padding:0}*{print-color-adjust:exact}}
</style><main><header><small>Austin &nbsp; / &nbsp; Early Warning System &nbsp; / &nbsp; Internal review</small>
<h1>Three versions of the April 2026 map</h1><p>INTRO</p>
<p>Public refers to the November 2026 map. Combined is the December 2026 release. Local uses the reviewed inventories, dwelling estimates and private portfolios. Combined applies those revisions across the expanded grid.</p></header>
<section><h2>Where classifications differ</h2><div class="cols"><div><label>Compare <select id="cmp">
<option>Public to combined</option><option>Local to combined</option><option>Public to local</option></select></label>
<div id="legend"></div><p id="context"></p><label>Inspect hex <input type="number" id="lookup" min="1" max="8031" value="6894"></label>
<div id="detail" aria-live="polite"></div><p>Hover or tap a cell, or enter its ID. Try 6894 for North Bluff or 5626 for Bouldin Oaks. Gray cells have no classification in either version.</p>
MATRIX<p>Changed includes all profile switches. Higher and lower count the subset that crosses concern tiers. Comparisons use shared hexes only. The observation date is fixed.</p></div>
<svg id="map" role="img" aria-label="Austin hexes by change in classification" viewBox="-3 -3 WIDTH 957">PATHS</svg></div></section>
<div class="cols"><section><h2>Who and what is counted</h2>ELIG<p>Homes covered are estimated and rounded. CODE cases and filings span 12 months. Demolition permits cover 24 months. The November model used broader permit selection and had no dwelling weights. Estimates describe authorizations.</p></section>
<section><h2>Current profiles</h2>PROFILES<p>Profiles are aligned by their distinguishing measures. Ownership shifts from a corporate index to the percentage of observed homes in presumed-private portfolios of 50 or more units. All eligible eviction filings count once.</p></section></div>
<section><h2>Current concern tiers</h2><div class="cols"><div>TIERCOUNTS</div><aside>The combined run places 332 hexes in high or very high concern, compared with 354 on the November map and 334 locally. The combined eviction profile retains 101 of the 109 November eviction hexes and adds seven. All 360 local ownership-profile hexes keep that profile.</aside></div></section>
<section><h2>Changes over time within each version</h2><div class="cols"><div>PAIRED</div>
<aside>Each version assigns April 2026 observations using its own April 2025 definitions and its own paired sample. The November historical comparison used seven profiles and one 311 measure. Its current map already had eight profiles. Both newer runs use separate structure-condition and property-abatement cases in both models.<br><br>Higher and lower refer to qualitative concern tiers. Within tier means the profile changed while its concern tier stayed the same. These figures describe exposure to pressure. They cannot determine which households moved.</aside></div>
<p><strong>One change in coverage.</strong> Although all three runs include 2,515 paired cells, 2,514 are common to all three. Bouldin Oaks (5626) enters with the local housing correction. North Bluff (6894) stays on the current map but has 85.2% common ownership coverage, below the 95% threshold for the paired analysis.</p>
<p>The local and combined runs agree on every 2025 profile. In 2026, hexes 3725 and 4540 switch from lower pressure in the local fit to amenity activity in the combined fit. One additional hex changes profile over time on balance.</p></section>
<section><h2>Historical outcomes for forecasting</h2><div class="cols"><div>OUTCOMES</div>
<aside>Each entry counts hexes and forecast start years with at least one event in the following one or three years. Windows overlap. These are historical labels for a future model. No forecast was trained.<br><br>The annual panels retain permit counts under the revised selection. Current and paired pressure scores weight qualifying permits by estimated homes. The revised panels have 8,672 permits over complete years, compared with 11,392 under the prior selection.</aside></div></section>
<footer>The November assignments come from the archived map. The historical reference comes from a replay of the published analysis, checked against the original transition counts. The December 18, 2026 public map uses the combined model.</footer></main>
<script>
const data=RECORDS, keys=Object.keys(data), pairs=[[0,2],[1,2],[0,1]],ranks=['Low','Moderate','High','Very high'];
const colors=['#e9eeed','#bdcbd0','#9d69aa','#b13a1c','#156892','#00816d','#79510c'],titles=['Outside comparison','Same profile','Within tier','Higher tier','Lower tier','Added','Lost'];
const by=id=>document.getElementById(id), paths=[...document.querySelectorAll('path')], index=new Map(paths.map(p=>[p.dataset.id,p]));
let last;
function detail(id){if(last)last.classList.remove('chosen');last=index.get(String(id));if(last)last.classList.add('chosen');
 by('detail').textContent=last?('Hex '+id+'\\n'+keys.map((k,i)=>{let h=data[k][id];return ['Public','Local','Combined'][i]+' · '+(h?h[0]+' / '+h[1]+' / '+h[2]+' homes':'Unclassified or outside grid')}).join('\\n')):'Enter a valid hex ID.'}
function draw(){let [a,b]=pairs[by('cmp').selectedIndex].map(i=>data[keys[i]]),n=colors.map(()=>0);
 for(let p of paths){let i=p.dataset.id,x=a[i],y=b[i];
 let c=!x?(!y?0:5):!y?6:x[0]===y[0]?1:x[1]===y[1]?2:ranks.indexOf(x[1])<ranks.indexOf(y[1])?3:4;
 n[c]++;p.style.fill=colors[c]}
 by('legend').innerHTML=titles.map((t,i)=>i&&n[i]?'<span><i style="background:'+colors[i]+'"></i>'+t+' '+n[i].toLocaleString()+'</span>':'').join('');
 by('context').textContent=(n[2]+n[3]+n[4])+' shared hexes changed profile. '+n[5]+' gained a classification and '+n[6]+' lost one.'; detail(by('lookup').value)}
by('map').addEventListener('pointerover',e=>{if(e.target.dataset.id)detail(e.target.dataset.id)});
by('map').addEventListener('click',e=>{if(e.target.dataset.id){by('lookup').value=e.target.dataset.id;detail(e.target.dataset.id)}});
by('lookup').oninput=e=>detail(e.target.value);by('cmp').onchange=draw;draw();
</script></html>"""
for key,val in dict(INTRO=intro, MATRIX=matrix, WIDTH=str(int(width)+7), PATHS=paths, ELIG=elig,PROFILES=profile_table,
                    PAIRED=paired, TIERCOUNTS=tier_table, OUTCOMES=observed, RECORDS=json.dumps(data,ensure_ascii=False).replace("</","<\\/")).items():
    html = html.replace(key,val)
(root/"review.html").write_text(html)
