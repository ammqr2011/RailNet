# RailNet paper (IEEE conference format)

`railnet_ieee.tex` (IEEEtran, two columns, A4) with `references.bib`; the built PDF is
`railnet_ieee.pdf`. Every number in it comes from `results/` and the claims database
(`scripts/verify_all_claims.py`), with its evidence tier stated in the text.

    cd paper && latexmk -pdf railnet_ieee.tex

Needs TeX Live with IEEEtran, TikZ and pgfplots (Debian/Ubuntu: `texlive-latex-recommended
texlive-publishers texlive-pictures texlive-science latexmk`).

Before submission: fill in the author block, the affiliation and the repository URL (the
bracketed placeholders), and check the target venue's own template and page limit.
