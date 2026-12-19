# Federated Learning for Healthcare Privacy

Minor Project — B.Tech Computer Science and Engineering
NRI Institute of Information Science & Technology, Bhopal
Submitted to Rajiv Gandhi Proudyogiki Vishwavidyalaya, Bhopal (M.P.)

**Team**
- Satyam Kumar Ahirwar (0115CS231101)
- Prashant Rahi (0115CS231072)
- Rohit Oad (0115CS231090)
- Prathvi Bhawsar (0115CS231073)

**Guide:** Ms. Kavita Varma

## Idea
Hospitals train a shared disease-prediction model **without sharing patient
data**. Each hospital trains locally on its own records and sends only model
updates to a central server, which combines them using **FedAvg**
(Federated Averaging). Optional **differential privacy** noise is added to
updates for extra protection.

## How to run
```bash
pip install -r requirements.txt
python main.py          # runs the full experiment, saves results/
python dashboard.py     # open http://localhost:8000
python tests/test_project.py
```

## What the experiment compares
| Approach | Privacy | Notes |
|---|---|---|
| Local-only | High | Each hospital alone; weaker model |
| Centralized | Low | All data pooled; reference only |
| Federated (FedAvg) | High | Data stays in hospitals |
| Federated + Differential Privacy | Very high | Small accuracy cost |

## Project structure
```
main.py            Experiment runner + graphs + dashboard generation
dashboard.py       Local web server for the dashboard (stdlib only)
src/data.py        Dataset generation + non-IID hospital partitions
src/model.py       Logistic regression (NumPy)
src/hospital.py    Hospital client (private data never leaves)
src/server.py      FedAvg aggregation server
src/privacy.py     Differential privacy (clipping + noise)
src/evaluate.py    Accuracy / precision / recall / F1 / AUC / loss
tests/             Simple correctness + privacy tests
results/           Generated metrics, graphs and dashboard.html
```

## Notes
- A synthetic diabetes-like dataset is generated so the project runs
  anywhere. To use a real dataset, replace `make_hospital_data()` in
  `src/data.py` with per-hospital CSV loading.
- Only `numpy` and `matplotlib` are required.
