"""Write docs/openapi.json from the FastAPI app (no database or model is loaded)."""

import json
from pathlib import Path

from ekp.api.app import create_app
from ekp.config import Settings

out = Path(__file__).resolve().parents[1] / "docs" / "openapi.json"
app = create_app(Settings(api_keys_json="{}"), platform=object(), runner=object())
out.write_text(json.dumps(app.openapi(), indent=1) + "\n")
print(f"wrote {out} ({len(app.openapi()['paths'])} paths)")
