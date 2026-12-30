import json, sys
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    raw = open(sys.argv[1], encoding="utf-8").read()
    i = raw.find("{")
    data = json.loads(raw[i:])
    data = data.get("result", data)
    json.dump(data, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for a in data["assessments"]:
        print(f"\n##### {a['lens']}: verdict={a['verdict']} sci={a['p_scientific']} prac={a['p_practical']} rq3={a['p_rq3_positive']}")
        for k in ("p_scientific_reasoning","p_practical_reasoning","p_rq3_reasoning","verdict_reasoning","data_recommendation","mvp_plan"):
            print(f"--{k}: {a[k]}")
        print("--decisive:", json.dumps(a["decisive_conditions"], ensure_ascii=False))
        print("--kill:", json.dumps(a["kill_risks"], ensure_ascii=False))
    print("FAILED:", data.get("failed"))
if __name__ == "__main__":
    main()
