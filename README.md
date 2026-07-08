# Workflow CI - Candra Charliansyah

Repository ini berisi MLflow Project untuk retraining model arah pergerakan saham IHSG.

## Menjalankan lokal

```bash
cd MLProject
pip install mlflow==2.19.0 pandas==2.2.3 scikit-learn==1.5.2 numpy==2.1.3
mlflow run . --env-manager=local
```

Workflow GitHub Actions berada di `.github/workflows/train.yml` dan berjalan pada `push` ke branch `main` atau `workflow_dispatch`.
