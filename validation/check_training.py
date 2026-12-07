import json
import re
from pathlib import Path

results = {}
for mode in ("dp", "naive", "megatron"):
    text = Path(f"results/unified-{mode}.log").read_text()
    matches = re.findall(r"Test Acc:\s*([0-9]*\.?[0-9]+)", text)
    assert len(matches) == 1, (mode, matches)
    accuracy = float(matches[0])
    assert accuracy > 0.85, (mode, accuracy)
    results[mode] = accuracy
Path("results/unified-summary.json").write_text(json.dumps(results, indent=2) + "\n")
print(results)
