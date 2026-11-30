from pathlib import Path
import nbformat as n

ROOT=Path(__file__).resolve().parents[1]
nb=n.v4.new_notebook()
nb.cells=[
    n.v4.new_markdown_cell('# Retrieval benchmark\nUse `scripts/evaluate_saved_retrieval.py --retrieval-dir eval/results/retrieval_live_20261130_214320_d0508` to recalculate the saved real BM25, Dense, and Hybrid rankings offline. The earlier offline-only snapshot is superseded. Current results use 29 title queries, 89 bodies, and one known source review per query; 20 candidate pools have at most five reviews (mean 4.6207), so Recall@5 is often capped and is not exhaustive topical recall.'),
    n.v4.new_code_cell("import pandas as pd, json\nfrom pathlib import Path\nr=Path('../eval/results')\nprint(json.load(open(r/'retrieval_aggregate.json', encoding='utf-8')))\ndf=pd.read_csv(r/'retrieval_per_query.csv'); df.head()")
]
nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}}
n.write(nb,ROOT/'eval/retrieval_eval.ipynb')
