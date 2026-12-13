"""
state.py
In-memory application state shared across API routers.
In production this would be replaced with a persistent store (Redis, DB, etc.).
"""

from typing import Optional

# Populated after /api/data/prepare
prepared_data: Optional[dict] = None

# Populated after /api/train
model = None
metrics: Optional[dict] = None
shap_values = None
shap_explainer = None
