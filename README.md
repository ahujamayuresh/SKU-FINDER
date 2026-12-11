# SKU Finder AI — Image-Based Product Recognition

**Find any product from its photo in seconds. No SKU code needed.**

SKU Finder AI is an image-based product identification system built for real inventory work. Upload a product photo and the system instantly matches it with the closest SKU from a catalogue of 10,000+ product images, with live stock details.

## Problem
Warehouse, store and support teams often have a product in hand — or its photo — but no SKU code. Searching manually through thousands of SKUs is slow and error-prone.

## Solution
- Upload, paste or drag-drop a product image
- The image is converted into deep-learning embeddings (DINOv2)
- Vector similarity search finds the closest matches in the catalogue
- Top 10 similar products shown with confidence scores
- Live inventory details displayed instantly: stock, WIP, MRP and product image

## Key Features
- **Image-to-SKU matching** — instant SKU prediction from a photo
- **Fast vector search** — optimised similarity search across 10K+ images
- **High accuracy** — DINOv2 deep-learning visual understanding
- **Top 10 results** — ranked matches with confidence scores
- **Live inventory data** — stock, WIP and MRP integration
- **Web interface** — simple, clean UI for daily team use
- **Cloud deployed** — 24/7 access from anywhere

## Technology Stack
| Area | Tools |
|---|---|
| Language | Python |
| Web framework | Flask, Gunicorn |
| Deep learning | PyTorch, Transformers (DINOv2) |
| Data | Pandas, NumPy, Google Sheets (live data source) |
| Search | Embedding similarity / vector matching |

## Use Cases
- Inventory management and warehouse SKU identification
- E-commerce catalogue matching
- Retail automation
- Visual product search

## Impact
- Product identification reduced from minutes of manual searching to seconds
- Fewer wrong-SKU errors in inventory and dispatch work
- Used daily by operations teams handling 8,300+ SKUs

---

**Developed by Mayuresh Ahuja** — Data Analyst | Business Intelligence | AI Automation
