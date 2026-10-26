# RailNet paper (IEEE conference format)

`railnet_ieee_v2.tex` is the current paper: six pages (IEEEtran, two columns, A4) with
`references.bib`, built as `railnet_ieee_v2.pdf`. It states each result once, with its
evidence tier, and keeps the modelled projections in a table of their own.
`railnet_ieee.tex` / `railnet_ieee.pdf` is the earlier, longer version (eight pages).

Every number in both comes from `results/` and the claims database
(`scripts/verify_all_claims.py`), with its evidence tier stated in the text.

    cd paper && latexmk -pdf railnet_ieee_v2.tex

Needs TeX Live with IEEEtran and TikZ (pgfplots for the earlier version) (Debian/Ubuntu: `texlive-latex-recommended
texlive-publishers texlive-pictures texlive-science latexmk`).

Before submission: fill in the department, organization, city and country (the bracketed
"to be determined" placeholders in the author block), and check the target venue's own
template and page limit.
