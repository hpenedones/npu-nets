import json,glob
R=[]
for f in sorted(glob.glob('results.jsonl')):
    R+=[json.loads(l) for l in open(f)]
R=[r for r in R if 'M' in r]
best={}
for r in R:
    key=(r['M'],r['K'],r['N'],r['dtin'],r['dtout'],r['emul'])
    if key not in best or r['mean_ms']<best[key]['mean_ms']: best[key]=r
print("| M x K x N | dtype (in>out) | tile mxkxn | ms/op | TFLOPS (mean) | TFLOPS (best iter) | % of 49.2 |")
print("|---|---|---|---|---|---|---|")
for k,r in sorted(best.items()):
    name=f"{r['dtin']}>{r['dtout']}"+(" (bf16 via bfp16 emu)" if r['emul'] else "")
    print(f"| {r['M']}x{r['K']}x{r['N']} | {name} | {r['tile']} | {r['mean_ms']:.3f} | {r['tflops_mean']:.1f} | {r['tflops_best']:.1f} | {100*r['tflops_mean']/49.15:.1f}% |")
