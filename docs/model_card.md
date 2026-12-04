| Item | Descrição |
|---|---|
| **Nome / versão** | churn-rfc-v1.0 |
| **Tipo** | **RandomForestClassifier** (`scikit-learn`), dentro de um `Pipeline` com pré-processamento |
| **Data de treino** | 2026-Nov-01 |
| **Autores** | **[preencher: nomes do grupo]** |
| **Artefato** | `models/champion.joblib` |
| **Metadata** | `models/champion_metadata.json` |
| **Reprodutibilidade** | `SEED = 4586`; dependências em `pyproject.toml` |
| **Modelos comparados** | `LogisticRegression` (baseline), `RandomForestClassifier`, `MLPClassifier` |
| **Serviço** | API FastAPI: `GET /health` e `POST /predict` |