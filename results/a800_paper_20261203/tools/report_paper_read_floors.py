"""Audit the LServe and Loki index floors under the common 32 B read cap."""

import json
from itertools import product
from pathlib import Path
import sys


def align(size):
    return (size+31)//32*32


def plane(tokens):
    return 64*tokens + align(8*tokens) + align(4*tokens)


def audit(tokens, budget, method):
    page, index = (64, ((tokens+63)//64)*4*144) if method == "lserve_p64_p16" else (
        32, sum(align(tokens*size) for size in (8, 2, 1)))
    pages = (tokens+page-1)//page
    counts = [min(page,tokens-page*i) for i in range(pages)]
    protected = {0, *range(max(0,tokens-128)//page,pages)}
    dense = 2*sum(map(plane,counts))
    cap = (dense*budget//100)//32*32
    pinned = 2*sum(plane(counts[i]) for i in protected)
    pair = 2*plane(page)
    return dict(method=method, tokens=tokens, budget_percent=budget, dense_bytes=dense, cap_bytes=cap,
                index_bytes=index, scan_bursts=index//32, protected_kv_bytes=pinned,
                room_after_index_and_protection=cap-index-pinned, full_optional_page_bytes=pair,
                status=("index_exceeds_cap" if index > cap else "index_and_protection_exceed_cap"
                        if index+pinned > cap else "index_and_protection_fit"))


if __name__ == "__main__":
    rows = [audit(t, b, s) for t,b,s in product((16466, 31848, 32737, 32768, 65505, 65536), (5,7,10),
                                               ("lserve_p64_p16", "loki_rank16_private"))]
    report = dict(layouts={"lserve_p64_p16": "P64 with four 144 B INT4 extrema subpages, including the padded tail",
                           "loki_rank16_private": "private sequential index with aligned INT4[16], FP16 scale, uint8 zero point planes"},
                  rows=rows)
    output = Path(sys.argv[1])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
