# Protokol Tuning dan Fine-tuning / Tuning and Fine-tuning Protocol

Dokumen ini mencatat protokol P3.11 dan P4 untuk bab metodologi. Setiap angka berasal dari kode di
`src/software_defects/models/` (`hyperparameter_space.py`, `hyperparameter_tuning.py`, `finetune_campaign.py`,
`protocol_audit.py`), sehingga dokumen ini dan kode tidak boleh berbeda.

## 1. Urutan Kerja

```
tune  ──►  frozen/<model>_<scenario>.json  ──►  finetune-all  ──►  audit-protocol
 │            dibekukan sebelum run final        train → evaluasi test → prune
 └─ hanya train dan val; test tidak pernah dibaca
```

## 2. Ruang Hyperparameter (P4.2)

Hanya lima nilai yang dituning. Sisanya (ukuran micro-batch, presisi, class weight, panjang input 512, aturan early
stopping) tetap dan dipakai bersama oleh tuning dan run final.

| Hyperparameter       | CodeBERT               | CodeT5-small           |
| -------------------- | ---------------------- | ---------------------- |
| learning rate        | 1e-5, 2e-5, 3e-5, 5e-5 | 3e-5, 5e-5, 1e-4, 2e-4 |
| effective batch size | 16, 32, 64             | 16, 32, 64             |
| epoch maksimum       | 3, 4, 5                | 3, 4, 5                |
| warmup ratio         | 0.06, 0.1, 0.2         | 0.06, 0.1, 0.2         |
| weight decay         | 0, 0.01, 0.1           | 0, 0.01, 0.1           |

* Kandidat: konfigurasi default (`t00`: lr 2e-5, batch efektif 32, 3 epoch, warmup 0.1, weight decay 0.01) ditambah
  undian acak tanpa pengembalian dari grid (benih `--search-seed`, default 2026). Daftar kandidat sama untuk semua
  scenario sebuah model, jadi pemenang antar scenario dapat dibandingkan, dan tuning tidak pernah lebih buruk dari
  default pada data validasinya.
* Batch efektif = micro-batch × akumulasi gradien. Micro-batch ditentukan perangkat keras (RTX 3050 6 GB: 4), jadi
  hash konfigurasi memakai hasil kalinya, bukan pasangannya.
* Budget: `--n-trials` (default 5 per scenario), `--tune-train-samples` (default 15,000, subsampel berstrata),
  `--tune-val-samples` (default 8,000), satu seed (`--tune-seed 42`). `tune --dry-run` menaksir jam maksimum dari hasil
  `benchmark-model`; early stopping hanya dapat mempersingkatnya.

## 3. Protokol Pemilihan (P4.3 sampai P4.5)

1. **Per scenario.** Tiap (model, scenario) dituning sendiri. Group K-Fold dituning di fold 0 dan hasilnya dibekukan
   untuk kelima fold.
2. **Hanya train dan val.** `TrainingExperiment` tidak pernah memuat split test.
3. **Early stopping (P4.4).** Berhenti bila PR-AUC val tidak naik selama `--patience` epoch (default 2); bobot epoch
   terbaik menurut PR-AUC val dipakai. Patience yang tidak mungkin aktif (`epoch <= patience + 1`) dianggap tidak ada,
   sehingga run tanpa early stopping dan run berkonfigurasi sama dengan patience semacam itu adalah pelatihan yang
   sama. Kurva loss train/val per run dan penanda overfit (loss val naik lebih dari 0.02 di atas minimumnya sementara
   loss train terus turun) dibuat oleh `learning-curves`.
4. **Pemenang.** Trial dengan PR-AUC val epoch terbaik tertinggi; seri dimenangkan trial lebih awal.
5. **Threshold (P4.5).** Dipilih dari skor val bobot terbaik dengan pencarian F1 yang sama seperti baseline
   (`ModelEvaluator` memanggil `DefectEvaluator.calculate_metrics_with_val_threshold`) dan dipakai apa adanya di test.
   Dicatat per run di `evaluation_registry.jsonl`; skor per baris disimpan di `scores/`.
6. **Pembekuan.** Pemenang ditulis ke `artifacts/tuning/<dataset>/frozen/<model>_<scenario>.json` (dilacak git) beserta
   semua trial, hash konfigurasi, commit, dan waktu pembekuan. Tiap trial punya berkas registri dan folder checkpoint
   sendiri (`trials/`, dihapus setelah trial selesai). `tune --force` ditolak bila ada run yang dilatih setelah pembekuan.

## 4. Fine-tuning Final (P3.11)

70 run: per model 3 seed (42, 43, 44) untuk 5 scenario non-fold dan 2 seed (42, 43) untuk tiap dari 5 fold dua
scenario Group K-Fold. `finetune-all` menjalankan `TrainingExperiment` dengan konfigurasi beku: latih, evaluasi test
(threshold dari val), lalu hapus checkpoint. Run yang sudah dievaluasi dengan konfigurasi beku dilewati, run yang
terputus dilanjutkan dari `*_last.pt`, dan pasangan (model, scenario) tanpa konfigurasi beku ditolak.

**Adopsi run lama.** Run yang dilatih sebelum tuning ada (dengan konfigurasi default) dihitung selesai bila hash
konfigurasinya sama dengan konfigurasi beku, yaitu bila default menang di scenario itu; melatih ulang hanya membuang jam
GPU. Bila tuning memilih konfigurasi lain, run lama scenario itu dilatih ulang dan entri lamanya digantikan (registri
bersifat tambah-saja, entri terbaru per run yang dipakai). Hash memakai batch efektif, bukan pasangan micro-batch dan
akumulasi, dan menganggap patience yang tak mungkin aktif (`epoch <= patience + 1`) sama dengan tanpa early stopping.

**Resume aman.** Checkpoint `*_last.pt` membawa tanda tangan (hash konfigurasi + seed). Checkpoint dengan tanda tangan
lain diabaikan. Checkpoint lama tanpa tanda tangan hanya dilanjutkan bila konfigurasi default adalah yang beku.

## 5. Audit Protokol (P4.6)

`audit-protocol` membaca hanya berkas yang dilacak git dan menulis `artifacts/tuning/<dataset>/protocol_audit.json`.
Keluar dengan kode 1 bila ada pelanggaran. Aturan: R1 run tanpa konfigurasi beku adalah run pra-tuning (peringatan);
R2 berkas utuh (hash cocok, metrik seleksi PR-AUC val, `test_data_touched` salah); R3a run lama yang diadopsi;
R4 run setelah pembekuan dengan konfigurasi lain adalah pelanggaran, run sebelum pembekuan dengan konfigurasi lain
adalah peringatan (digantikan); R5 pemenang dapat diturunkan ulang dari registri trial; R6 semua trial berbudget sama;
R7 semua trial selesai sebelum pembekuan; R8 tidak ada metrik test di registri latih/trial; R9 kelengkapan run
(peringatan); R10 evaluasi test yang terjadi sebelum pembekuan diungkap sebagai peringatan.

## 6. Ancaman Validitas / Threats to Validity (untuk P8.6)

* **Urutan.** Konfigurasi default CodeBERT sudah dievaluasi di test sebelum tuning dijalankan (lihat R10). Pemilihan
  konfigurasi hanya memakai val dan tidak pernah membaca hasil itu, tetapi urutan ketat "bekukan, lalu sentuh test"
  tidak berlaku untuk run tersebut. Bila default menang, run itu diadopsi dan hasilnya sah dengan catatan ini; bila
  tidak, evaluasinya digantikan dan tidak dilaporkan.
* Tuning memakai subsampel train dan satu seed; konfigurasi terbaik pada subsampel dapat berbeda dari yang terbaik
  pada data penuh.
* Val dibuat per commit dari repositori train, sehingga tidak mencerminkan pergeseran domain; konfigurasi dipilih untuk
  generalisasi dalam repositori yang sama, bukan lintas domain.
* Group K-Fold dituning di fold 0, yang val-nya berasal dari repositori yang menjadi test di fold lain. Hanya
  hyperparameter, bukan bobot, yang melihat repositori itu.
* Ruang pencarian acak dengan 5 trial tidak menjamin optimum; ini kompromi dengan budget GPU laptop.
