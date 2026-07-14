"""Generate synthetic financial-services contracts for demos and load tests."""
import argparse
import random
from pathlib import Path

PARTIES = ["Meridian Capital LLC", "Northbridge Bank NA", "Atlas Clearing Ltd",
           "Vertex Asset Management", "Suncoast Financial Group", "Pallas Trust Co"]
LAWS = ["the State of New York", "England and Wales", "the State of Delaware", "Singapore"]
CAPS = ["the fees paid in the preceding twelve (12) months", "USD 1,000,000",
        "two times the annual contract value"]

OPTIONAL = [
    "Each party shall comply with all applicable data protection laws, including the GDPR and CCPA, when processing personal data under this Agreement.",
    "Client shall have the right to audit Vendor's books and records relating to the Services upon thirty (30) days written notice.",
    "Vendor represents that it maintains an anti-money laundering (AML) and know your customer (KYC) program consistent with applicable regulations.",
    "Each party shall comply with all applicable sanctions programs, including those administered by OFAC.",
    "Vendor's aggregate liability under this Agreement shall not exceed {cap}.",
]

BASE = """MASTER SERVICES AGREEMENT

This Master Services Agreement (the "Agreement") is entered into by and between {a} ("Client") and {b} ("Vendor").

1. SERVICES. Vendor shall provide transaction processing and reporting services to Client as described in each Statement of Work.

2. CONFIDENTIALITY. Each party shall hold the other party's Confidential Information in strict confidence and shall not disclose it to any third party.

3. TERM AND TERMINATION. Either party may terminate this Agreement upon {days} days prior written notice to the other party.

4. GOVERNING LAW. This Agreement shall be governed by the laws of {law}.

{extras}

IN WITNESS WHEREOF, the parties have executed this Agreement as of the Effective Date.
"""


def make_contract(rng: random.Random) -> str:
    a, b = rng.sample(PARTIES, 2)
    extras = [s.format(cap=rng.choice(CAPS)) for s in OPTIONAL if rng.random() > 0.45]
    numbered = "\n\n".join(f"{i + 5}. {s}" for i, s in enumerate(extras))
    return BASE.format(a=a, b=b, days=rng.choice([30, 60, 90]), law=rng.choice(LAWS),
                       extras=numbered)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=25)
    parser.add_argument("--out", default="data/sample_contracts")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(args.count):
        (out / f"contract_{i:04d}.txt").write_text(make_contract(rng))
    print(f"Wrote {args.count} contracts to {out}/")
