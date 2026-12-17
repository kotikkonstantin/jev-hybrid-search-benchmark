"""Generate a standalone vector summary for the GitHub README."""

import json
from pathlib import Path

from ranking import OUT


def generate():
    summary = json.loads((OUT / "summary.json").read_text())
    t = summary["test"]
    c = t["contrasts"]["Jev vs Cross-encoder"]
    chart = [
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 425" role="img" aria-labelledby="title desc">
<title id="title">FiQA ranking quality</title>
<desc id="desc">Mean nDCG at ten on the held-out test set. Higher is better.</desc>
<rect width="960" height="425" rx="14" fill="#f6f6ef"/>
<g font-family="Arial, sans-serif" fill="#142f2c">
<text x="40" y="44" font-size="15" font-weight="bold" letter-spacing="2">FiQA   /   TEST SPLIT</text>
<text x="920" y="44" text-anchor="end" font-size="15">648 questions   ·   30 candidates per query</text>
<text x="40" y="96" font-family="Georgia, serif" font-size="39">Ranking quality at ten</text>
<text x="920" y="94" text-anchor="end" font-size="17">nDCG@10 ↑</text>"""
    ]
    for i in range(6):
        x = 222 + 123 * i
        chart.append(
            f'<path d="M{x} 133 v195" stroke="#d1dcd6"/><text x="{x}" y="125" text-anchor="middle" font-size="13">{i / 5:.1f}</text>'
        )
    for i, s in enumerate(t["stats"]):
        y = 141 + i * 50
        color = ["#82968a", "#385774", "#006c5b", "#ae651f"][i]
        chart.append(
            f'<text x="40" y="{y + 22}" font-size="20">{s["name"]}</text><rect x="222" y="{y}" width="{s["ndcg"] * 615:.2f}" height="29" rx="3" fill="{color}"/><text x="920" y="{y + 22}" font-weight="bold" font-size="20" text-anchor="end">{s["ndcg"]:.4f}</text>'
        )
    chart.append(f"""<path d="M40 351 H920" stroke="#abbab1"/>
<text x="40" y="393" font-size="19">Jev − cross-encoder   <tspan font-weight="bold">{c["delta"]:+.4f}</tspan></text>
<text x="920" y="393" font-size="18" text-anchor="end">Paired 95% CI   [{c["low"]:+.4f}, {c["high"]:+.4f}]</text>
</g></svg>""")
    Path("quality.svg").write_text("\n".join(chart) + "\n")


if __name__ == "__main__":
    generate()
