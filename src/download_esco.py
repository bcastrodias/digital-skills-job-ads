# Downloads the "Digital" collection of ESCO v1.2.0 in Portuguese (pt-PT) from the public ESCO API.
# Usage: python src/download_esco.py data/esco/esco_digital_pt_v1.2.0.csv
import csv, json, sys, time, urllib.request, urllib.parse
B = "https://ec.europa.eu/esco/api/resource/skill"
P = {"isInScheme": "http://data.europa.eu/esco/concept-scheme/6c930acd-c104-4ece-acf7-f44fd7333036", "language": "pt",
     "selectedVersion": "v1.2.0", "full": "true", "limit": "50"}
lin, off, total = [], 0, None
while total is None or off * 50 < total:
    u = B + "?" + urllib.parse.urlencode({**P, "offset": str(off)})
    for t in range(4):
        try:
            d = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "research-client"}), timeout=120)); break
        except Exception as e:
            print("error", e, file=sys.stderr); time.sleep(5)
    else:
        raise SystemExit("failed")
    total = d["total"]
    for uri, r in d.get("_embedded", {}).items():
        L = r.get("_links", {})
        lin.append({"uri": uri, "preferido": (r.get("preferredLabel") or {}).get("pt", ""),
                    "alternativos": " | ".join((r.get("alternativeLabel") or {}).get("pt", []) or []),
                    "preferido_en": (r.get("preferredLabel") or {}).get("en", ""),
                    "tipo": "; ".join(x.get("title", "") for x in L.get("hasSkillType", [])),
                    "grupo": "; ".join(x.get("title", "") for x in L.get("broaderHierarchyConcept", []))})
    off += 1
    print(off, len(lin), file=sys.stderr); time.sleep(0.5)
with open(sys.argv[1], "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(lin[0])); w.writeheader(); w.writerows(lin)
print(len(lin), "skills;", sum(bool(x["alternativos"]) for x in lin), "with an alternative label in pt")
