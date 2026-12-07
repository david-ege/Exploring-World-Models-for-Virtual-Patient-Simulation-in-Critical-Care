# summarize_diagnostics.py <run_dir>
# Parses the finetune_iql.py logs written by run_diagnostics.sh into one markdown report.
import ast, os, re, sys

run_dir = sys.argv[1]
STEP_RE = re.compile(r"step (\d+): (\{.*\})\s*$")
KEYS = ['q', 'q_real', 'q_synth', 'v', 'v_next_real', 'v_next_synth', 'tgt_real', 'tgt_synth',
        'r_synth', 'norm_next_real', 'norm_next_synth', 'q_loss', 'actor_loss', 'target_clip_frac']


def parse(path):
    steps, shift, errors, header = [], [], [], []
    lines = open(path, errors='replace').read().splitlines()
    for i, line in enumerate(lines):
        m = STEP_RE.search(line)
        if m:
            try:
                steps.append((int(m.group(1)), ast.literal_eval(m.group(2))))
            except (ValueError, SyntaxError):
                pass
        if '[state shift]' in line:
            shift = lines[i:i + 6]
        if line.startswith('Discount'):
            header.append(line)
        if 'Traceback' in line or 'Error' in line:
            errors.append(line)
    if errors:   # keep the tail of the traceback, it names the actual problem
        errors = lines[-15:]
    return steps, shift, errors, header


def verdict(steps):
    if not steps:
        return 'NO DATA'
    q0, qN = steps[0][1].get('q', float('nan')), steps[-1][1].get('q', float('nan'))
    clip = max(d.get('target_clip_frac', 0.0) for _, d in steps)
    if abs(qN) > max(10.0, 10 * abs(q0)):
        return f'DIVERGED (q {q0:.2f} -> {qN:.1f})'
    if clip > 0.01:
        return f'BOUNDED BY CLIP ONLY (max clip frac {clip:.1%}, q {q0:.2f} -> {qN:.2f})'
    return f'STABLE (q {q0:.2f} -> {qN:.2f})'


runs = sorted(f[:-4] for f in os.listdir(run_dir) if f.endswith('.log'))
print(f"# Fine-tune diagnostics — {run_dir}\n")
print("| run | exit | verdict |\n|---|---|---|")
parsed = {}
for r in runs:
    parsed[r] = parse(os.path.join(run_dir, r + '.log'))
    ex_path = os.path.join(run_dir, r + '.exit')
    ex = open(ex_path).read().strip() if os.path.exists(ex_path) else '?'
    print(f"| {r} | {ex} | {verdict(parsed[r][0])} |")

for r in runs:
    steps, shift, errors, header = parsed[r]
    print(f"\n## {r}\n")
    for h in header:
        print(h + "  ")
    if errors:
        print("**Errors (log tail):**\n```\n" + "\n".join(errors) + "\n```")
    if shift:
        print("```\n" + "\n".join(s.strip() for s in shift) + "\n```")
    if not steps:
        continue
    present = [k for k in KEYS if k in steps[0][1]]
    print("| step | " + " | ".join(present) + " |")
    print("|---" * (len(present) + 1) + "|")
    for s, d in steps:
        if s % 1000 == 0 or s == steps[-1][0]:
            print(f"| {s} | " + " | ".join(f"{d[k]:.4g}" for k in present) + " |")