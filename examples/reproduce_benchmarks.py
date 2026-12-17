"""Display the primary H=3 and H=24 benchmark leaderboard and paired bootstrap CIs."""
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / 'results'


def main() -> None:
    s3 = pd.read_csv(RESULTS / 'flagship_3seed_summary.csv')
    ov = pd.read_csv(RESULTS / 'main_benchmark_overall.csv')
    bt = pd.read_csv(RESULTS / 'flagship_paired_bootstrap_ci.csv')

    for h in (3, 24):
        print(f'\n=== Main Held-Out Test H={h} (6-domain macro causal MASE_s, lower is better) ===')
        m3 = s3[(s3['horizon'] == h) & (s3['domain'] == 'MACRO_6DOM')].iloc[0]
        ov_h = ov[ov['horizon'] == h].set_index('method')
        nl = [ov_h.loc[f'v4shift_no_llm_domain_h{h}_s{s}:shared', 'macro_6dom_mase_s'] for s in (11, 29, 47)]
        print(f'  TS-Foundation-Direct (3-seed ensemble) : {m3["mase_s_ens"]:.4f}')
        print(f'  TS-Foundation-Direct (3-seed mean±SD)  : {m3["mase_s_mean"]:.4f} ± {m3["mase_s_sd"]:.4f}')
        print(f'  Ablation: No-LLM (3-seed mean±SD)      : {pd.Series(nl).mean():.4f} ± {pd.Series(nl).std(ddof=1):.4f}')
        for base in ('Chronos-2', 'Moirai-2', 'TimesFM-2.5', 'full50', 'PatchTST', 'Time-LLM'):
            val = ov_h.loc[base, 'macro_6dom_mase_s']
            sub = bt[(bt['horizon'] == h) & (bt['ours'] == '3seed_mean_err') & (bt['baseline'] == base)]
            ci_str = ''
            if len(sub):
                r = sub.iloc[0]
                ci_str = f'  | flagship gain {r["delta_mase_s"]:+.4f} ({r["rel_improve_pct"]:+.1f}%), p={r["win_p"]:.4f}'
            print(f'  {base:<38} : {val:.4f}{ci_str}')


if __name__ == '__main__':
    main()
