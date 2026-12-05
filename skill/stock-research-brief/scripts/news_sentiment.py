#!/usr/bin/env python3
"""Score financial headlines with FinBERT (ProsusAI/finbert) and print JSON.

Optional: if transformers/torch are not installed, the script exits with
code 2 and the agent should judge sentiment itself.

Usage:
    python news_sentiment.py "Nvidia beats estimates" "Chip export curbs widen"
    cat headlines.txt | python news_sentiment.py -      # one headline per line

Requires: transformers, torch (first run downloads the ~440 MB model).
"""
import json
import sys


def main():
    args = sys.argv[1:]
    if args == ["-"]:
        headlines = [line.strip() for line in sys.stdin if line.strip()]
    else:
        headlines = [a.strip() for a in args if a.strip()]
    if not headlines:
        sys.exit("No headlines given. Pass them as arguments or use '-' to read stdin.")

    try:
        from transformers import pipeline
    except ImportError:
        print(json.dumps({"available": False,
                          "reason": "transformers not installed; judge sentiment manually"}))
        sys.exit(2)

    clf = pipeline("text-classification", model="ProsusAI/finbert", top_k=None, truncation=True)
    sign = {"positive": 1, "negative": -1, "neutral": 0}

    scored = []
    for text, probs in zip(headlines, clf(headlines)):
        p = {d["label"]: d["score"] for d in probs}
        label = max(p, key=p.get)
        # net score in [-1, 1]: P(positive) - P(negative)
        scored.append({"headline": text, "label": label,
                       "confidence": round(p[label], 3),
                       "net_score": round(p.get("positive", 0) - p.get("negative", 0), 3)})

    net = sum(s["net_score"] for s in scored) / len(scored)
    counts = {k: sum(s["label"] == k for s in scored) for k in sign}
    print(json.dumps({
        "available": True,
        "model": "ProsusAI/finbert",
        "n_headlines": len(scored),
        "mean_net_score": round(net, 3),
        "overall": "bullish" if net > 0.15 else "bearish" if net < -0.15 else "neutral",
        "label_counts": counts,
        "headlines": scored,
    }, indent=2))


if __name__ == "__main__":
    main()
