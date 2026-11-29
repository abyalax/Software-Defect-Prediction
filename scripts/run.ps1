# Evaluasi 28 run CodeBERT lama, lalu hapus best.pt dan last.pt-nya
uv run python -m software_defects evaluate --dataset defectors --model codebert

# Selesaikan CodeBERT. Sisa 6 run ada di Group_KFold_Non_ML (fold 2–4). Perintah kedua memastikan ML_DL fold4 seed43 tuntas. Run yang sudah selesai akan di-skip, dan kalau run itu belum selesai ia dilanjutkan dari last.pt:
uv run python -m software_defects train --dataset defectors --scenario Group_KFold_Non_ML --model codebert --batch-size 4 --grad-accum 8 --gradient-checkpointing --resume
uv run python -m software_defects train --dataset defectors --scenario Group_KFold_ML_DL --model codebert --batch-size 4 --grad-accum 8 --gradient-checkpointing --resume

# CodeT5-small (35 run). Cek micro-batch terbesar yang muat di VRAM, kalau belum pernah dibenchmark:
uv run python -m software_defects benchmark-model --dataset defectors --model codet5 --gradient-checkpointing

$scenarios = 'ML_to_NonML','NonML_to_ML','Repository_Level_Split','Within_Domain_ML_DL','Within_Domain_Non_ML','Group_KFold_ML_DL','Group_KFold_Non_ML'
foreach ($s in $scenarios) {
  uv run python -m software_defects train --dataset defectors --scenario $s --model codet5 --batch-size 8 --grad-accum 4 --gradient-checkpointing --resume
  if ($LASTEXITCODE -ne 0) { break }
}

uv run python -m software_defects report-results --dataset defectors
(Get-Content artifacts\report\defectors\model_evaluation\evaluation_registry.jsonl).Count
Get-ChildItem artifacts\model\defectors

git add artifacts/report/defectors/model_training artifacts/report/defectors/model_evaluation
git commit -m "feat: results 70 evaluated runs, scores and checkpoint hashes"

# P6.7, sensitivitas openpilot (baseline): jalankan per scenario, untuk tfidf dan length.
uv run python -m software_defects run-baseline --dataset defectors --scenario Repository_Level_Split --model tfidf --exclude-repos openpilot