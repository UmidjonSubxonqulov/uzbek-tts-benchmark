import json, sys, glob, os, collections, statistics
def main():
    root = sys.argv[1]
    files = sorted(glob.glob(os.path.join(root, "data/manifests/*.raw.jsonl")))
    files += [os.path.join(root, "data/manifests/large_train.final.jsonl")]
    for f in files:
        hours = collections.Counter(); n = collections.Counter(); sr = collections.Counter()
        rms = collections.defaultdict(list); ds_of = {}
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                s = r.get("speaker_id") or "?"
                key = (r.get("dataset"), s)
                hours[key] += r.get("duration", 0) / 3600; n[key] += 1
                sr[(r.get("dataset"), r.get("orig_sr"))] += 1
                m = r.get("meta") or {}
                if "rms" in m: rms[key].append(m["rms"])
        tot = sum(hours.values())
        print(f"\n== {os.path.basename(f)}: {tot:.1f} h, {len(hours)} speakers")
        print("   orig_sr:", dict(sr.most_common(6)))
        for i, (k, h) in enumerate(hours.most_common(12)):
            med = statistics.median(rms[k]) if rms[k] else None
            print(f"   #{i+1:2d} {k[0]:22s} {h:6.2f} h  {n[k]:6d} utt  med_dur {h*3600/n[k]:5.1f}s  rms_med {med}")
        for thr in (1, 2, 5, 10):
            print(f"   speakers >= {thr} h: {sum(1 for h in hours.values() if h >= thr)}")
if __name__ == "__main__":
    main()
