# Demo

This repository ships with a small **synthetic demo catalogue**
(`demo_catalogue.csv`) so anyone can run the project without private
company data.

## Run locally
```bash
pip install -r requirements.txt
python build_embeddings.py   # creates embeddings.npy from catalogue images
python app.py                # http://localhost:5000
```

## Try it
1. Open the home page
2. Upload any product photo
3. Get the Top 10 matching SKUs with confidence scores, stock and MRP

## Production setup
In production, the catalogue and live stock come from the inventory
system (Google Sheets live data source), embeddings are precomputed for
10,000+ product images, and the app is deployed on cloud hosting with
role-based login for the operations team.
