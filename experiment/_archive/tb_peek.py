import glob, sys, traceback
try:
    from tensorboard.backend.event_processing import event_accumulator
except Exception:
    traceback.print_exc(); sys.exit(1)
_run = sys.argv[1] if len(sys.argv) > 1 else "/mnt/nas1/disk06/bowenguo/codes/medrl/data_full/out_grpo_mr_full"
fs = sorted(glob.glob(_run + "/runs/*/events.*"))
if not fs:
    print("no event files"); sys.exit(0)
ea = event_accumulator.EventAccumulator(fs[-1], size_guidance={'scalars': 0}); ea.Reload()
scal = ea.Tags().get('scalars', [])
print("event file:", fs[-1].split('/')[-1])
print("scalar tags:", len(scal))

def show(tag, label):
    if tag in scal:
        v = ea.Scalars(tag)
        print(f"  {label:14} step {v[-1].step:4d} = {v[-1].value:+.4f}   (logged {len(v)})")
        return v
    return None

print("=== latest ===")
show('train/epoch', 'epoch')
show('train/reward', 'reward')
show('train/rewards/mcq_accuracy_reward/mean', 'mcq_acc')
show('train/rewards/medvlm_format_reward/mean', 'format')
show('train/reward_std', 'reward_std')
show('train/kl', 'kl')
show('train/loss', 'loss')
show('train/grad_norm', 'grad_norm')
show('train/learning_rate', 'lr')
show('train/completions/mean_length', 'compl_len')

print("=== trend (sampled) ===")
for tag, lab in [('train/reward', 'reward'),
                 ('train/rewards/medvlm_format_reward/mean', 'format'),
                 ('train/rewards/mcq_accuracy_reward/mean', 'mcq')]:
    if tag in scal:
        v = ea.Scalars(tag)
        pts = v[::max(1, len(v) // 8)]
        print(f"  {lab:8}:", " ".join(f"{p.value:.2f}@{p.step}" for p in pts))
if not any(t.startswith('train/reward') for t in scal):
    print("reward tags not present yet; all tags:", scal[:20])
