# RailNet paper (IEEE conference format)

`railnet_ieee_v3.tex` is the camera-ready paper for SCIBT 2027 (Paper ID 243): six pages, like the submitted
version, so no extra-page fee (IEEEtran, two columns, US Letter: the margins SCIBT states are the Letter template's; no PDF bookmarks or links) with `references.bib`, built as `railnet_ieee_v3.pdf`. **This is the file to submit.**
`railnet_ieee_v3_8pages.tex` / `.pdf` is the longer eight-page form of the same camera-ready text (more
detail, a compilation table and a table of the RTL runs), kept for reference only; it is not for submission. It answers
the 34 reviewer comments of the conditional acceptance; `response_to_reviewers.tex` /
`.pdf` is the point-by-point response, each comment quoted verbatim with the section and
table where it is addressed. The new measurements behind it are produced by
`research/route_terms_by_class.py`, `research/projection_sensitivity.py`,
`research/table5_example.py`, `research/decode_trace.py` and
`research/weight_special_values.py` (results in `results/`).

`railnet_ieee_v2.tex` / `.pdf` is the submitted (reviewed) six-page version;
`railnet_ieee.tex` / `railnet_ieee.pdf` the earlier, longer version (eight pages).

Every number in both comes from `results/` and the claims database
(`scripts/verify_all_claims.py`), with its evidence tier stated in the text.

    cd paper && latexmk -pdf railnet_ieee_v3.tex && latexmk -pdf response_to_reviewers.tex

Needs TeX Live with IEEEtran and TikZ (pgfplots for the earlier version) (Debian/Ubuntu: `texlive-latex-recommended
texlive-publishers texlive-pictures texlive-science latexmk`).

Authors: Ammar Negm (first author) and Mohamed Negm (corresponding author), both at the Arab Open
University, Muscat, Oman; the author block is in `railnet_ieee_v3.tex`. Before submission: validate the PDF with IEEE PDF
eXpress (Conference ID 71700X), check it against the official SCIBT 2027 template and page
limit, and upload it to the CMT portal (deadline 21 Dec 2026).
