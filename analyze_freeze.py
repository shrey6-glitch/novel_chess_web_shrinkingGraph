#!/usr/bin/env python3
"""
analyze_freeze.py - analyse train -> freeze -> test runs (llm_player.py --test-games N).

    python3 analyze_freeze.py --freeze 'runs/LLM_freeze_*' \
        --nonotes 'runs/LLM_nonotes_*' --shuffled 'runs/LLM_shuf_*' --out freeze_report

--freeze   runs with their own trained+frozen notes (the experiment)
--nonotes  controls: test games with NO notes
--shuffled controls: test games with another run's frozen notes (--notes-file)
Reads run_result.json in each run folder. Writes <out>.png and <out>.csv.
"""
import argparse, csv, glob, json, os, random


def load(pattern):
    rows = []
    for d in sorted(glob.glob(pattern)):
        f = os.path.join(d, "run_result.json")
        if os.path.isfile(f):
            r = json.load(open(f)); r["dir"] = d; rows.append(r)
    return rows


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    if len(x) < 3: return None
    rx, ry = ranks(x), ranks(y); n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** .5
    return num / den if den else None


def perm_p(x, y, n=20000, seed=0):
    obs = spearman(x, y)
    if obs is None: return None, None
    rnd = random.Random(seed); y2 = list(y); hits = 0
    for _ in range(n):
        rnd.shuffle(y2); s = spearman(x, y2)
        if s is not None and abs(s) >= abs(obs) - 1e-12: hits += 1
    return obs, (hits + 1) / (n + 1)


def mean(v): return sum(v) / len(v) if v else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--freeze", required=True); ap.add_argument("--nonotes"); ap.add_argument("--shuffled")
    ap.add_argument("--out", default="freeze_report")
    a = ap.parse_args()
    F = load(a.freeze); N = load(a.nonotes) if a.nonotes else []; S = load(a.shuffled) if a.shuffled else []
    if not F: raise SystemExit("no run_result.json found for --freeze")

    print(f"\n{len(F)} freeze runs")
    print(f"{'run':<34}{'met':>5}{'train#':>7}{'last-W margin':>14}{'train mean':>11}{'test wins':>10}{'test margin':>12}")
    for r in F:
        print(f"{os.path.basename(r['dir']):<34}{str(r['criterion_met']):>5}{r['train_games']:>7}"
              f"{r['train_final_window_margin']:>14}{r['train_mean_margin']:>11.2f}"
              f"{r['test_wins']:>7}/{r['test_games']:<2}{r['test_mean_margin']:>+12.2f}")

    def pooled(rs):
        w = sum(r["test_wins"] for r in rs); g = sum(r["test_games"] for r in rs)
        return w, g, mean([r["test_mean_margin"] for r in rs])
    print("\nPooled test results (wins/games, mean of per-run mean margin):")
    for name, rs in [("frozen notes (all runs)", F), ("  criterion met", [r for r in F if r["criterion_met"]]),
                     ("  criterion NOT met", [r for r in F if not r["criterion_met"]]),
                     ("control: no notes", N), ("control: shuffled notes", S)]:
        if rs:
            w, g, m = pooled(rs); print(f"  {name:<26}{w:>4}/{g:<4} ({w / g:5.0%})  margin {m:+.2f}   [{len(rs)} runs]")

    print("\nDoes training margin predict test performance? (Spearman, permutation p)")
    for lab, key in [("last-window margin", "train_final_window_margin"), ("mean train margin", "train_mean_margin")]:
        xs = [r[key] for r in F if r[key] is not None]; ys = [r["test_wins"] for r in F if r[key] is not None]
        rho, p = perm_p(xs, ys)
        print(f"  {lab:<20} rho={rho:+.2f}  p={p:.3f}" if rho is not None else f"  {lab:<20} (need >=3 runs)")
    print("\nNote: with ~10 test games per run, one run's win count is noisy (+/-15 points); "
          "judge the correlation and the pooled comparison, not single runs.")

    with open(a.out + ".csv", "w", newline="") as f:
        cols = ["dir", "criterion_met", "games_to_criterion", "train_games", "train_final_window_margin",
                "train_mean_margin", "train_wins", "test_wins", "test_games", "test_mean_margin"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(F)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        for k, (key, title) in enumerate([("train_final_window_margin", "Margin over last training window"),
                                          ("train_mean_margin", "Mean margin over all training games")]):
            pts = [(r[key], r["test_wins"] / r["test_games"], r["criterion_met"]) for r in F if r[key] is not None]
            for met, c, lab in [(True, "#1f77b4", "criterion met"), (False, "#999999", "not met")]:
                xs = [p[0] for p in pts if p[2] == met]; ys = [p[1] for p in pts if p[2] == met]
                ax[k].scatter(xs, ys, c=c, s=55, label=lab, zorder=3)
            for rs, c, lab in [(N, "#d62728", "no-notes control"), (S, "#2ca02c", "shuffled-notes control")]:
                if rs:
                    w_, g_, _ = pooled(rs); ax[k].axhline(w_ / g_, color=c, ls="--", lw=1.3, label=f"{lab} ({w_ / g_:.0%})")
            ax[k].set_xlabel(title); ax[k].set_ylabel("fraction of test games won"); ax[k].set_ylim(-0.03, 1.03)
            ax[k].grid(alpha=.25); ax[k].legend(fontsize=8)
        fig.suptitle("Training margin vs. performance of the frozen notes on 10 fresh test games")
        fig.tight_layout(); fig.savefig(a.out + ".png", dpi=150)
        print(f"\nwrote {a.out}.png and {a.out}.csv")
    except ImportError:
        print(f"\nwrote {a.out}.csv (install matplotlib for the plot)")


if __name__ == "__main__":
    main()
