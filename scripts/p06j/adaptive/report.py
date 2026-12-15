"""Render the checked episode metrics as a self-contained, offline comparison."""
from pathlib import Path
import json,csv
D=Path(__file__).resolve().parents[3]/'results/terrain_memory/p06j/adaptive'
def main():
    with (D/'positions.csv').open(encoding='utf8') as f:rows=list(csv.DictReader(f))
    at=json.loads((D/'status.json').read_bytes())['at']
    html=Path(__file__).with_name('dashboard.html.in').read_text(encoding='utf8')
    (D/'compare.html').write_bytes(html.replace('/*ROWS*/',json.dumps(rows,ensure_ascii=False,separators=(',',':'))).replace('/*TIME*/',at).encode())
if __name__=='__main__':main()
