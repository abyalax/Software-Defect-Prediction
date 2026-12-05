# 1. Taksir jam tuning (benchmark CodeBERT dan CodeT5 sudah ada). Atur --n-trials / --tune-train-samples sesuai hasilnya.
# uv run python -m software_defects tune --dataset defectors --model codebert --batch-size 4 --grad-accum 8 --gradient-checkpointing --dry-run
# Done

# uv run python -m software_defects tune --dataset defectors --model codet5  --batch-size 8 --grad-accum 4 --gradient-checkpointing --dry-run
# Done

# 2. Tuning (resumable). Flag batch/grad-accum sama dengan run train kamu sebelumnya.
# $env:PYTORCH_CUDA_ALLOC_CONF = "garbage_collection_threshold:0.8"
# uv run python -m software_defects tune --dataset defectors --model codebert --batch-size 4 --grad-accum 8 --gradient-checkpointing --resume 
# Done

# $env:PYTORCH_CUDA_ALLOC_CONF = "garbage_collection_threshold:0.8"
# uv run python -m software_defects tune --dataset defectors --model codet5  --batch-size 8 --grad-accum 4 --gradient-checkpointing

# Paused On this Command
uv run python -m software_defects learning-curves --dataset defectors --stage tuning
# Lihat pemenang tiap scenario: artifacts/tuning/defectors/frozen/*.json  (selection.best_trial, gain_over_default)

# 3. 70 run final (latih + evaluasi test + hapus checkpoint). Ulangi sampai pending 0.
uv run python -m software_defects finetune-all --dataset defectors --dry-run
uv run python -m software_defects finetune-all --dataset defectors --model codebert --max-hours 10
uv run python -m software_defects finetune-all --dataset defectors --model codet5  --max-hours 10

# 4. Hasil akhir
uv run python -m software_defects learning-curves --dataset defectors --stage final
uv run python -m software_defects audit-protocol --dataset defectors
uv run python -m software_defects report-results --dataset defectors
(Get-Content artifacts\report\defectors\model_evaluation\evaluation_registry.jsonl).Count   # target 70
Get-ChildItem artifacts\model\defectors

git add artifacts/tuning artifacts/report/defectors/model_training artifacts/report/defectors/model_evaluation
git commit -m "feat: tuning, frozen configs, 70 evaluated runs, protocol audit"

# 5. Baseline openpilot (tetap dari run.ps1 lama)
uv run python -m software_defects run-baseline --dataset defectors --scenario Repository_Level_Split --model tfidf --exclude-repos openpilot