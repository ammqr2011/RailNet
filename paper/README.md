# RailNet paper (IEEE conference format)

| File | What it is |
|---|---|
| [`railnet_ieee_v3.tex`](railnet_ieee_v3.tex) / [`.pdf`](railnet_ieee_v3.pdf) | **Camera-ready paper for SCIBT 2027 (Paper ID 243): the file to submit.** Six pages, like the submitted version, so no extra-page fee (IEEEtran, two columns, US Letter; no PDF bookmarks or links) |
| [`response_to_reviewers.tex`](response_to_reviewers.tex) / [`.pdf`](response_to_reviewers.pdf) | Point-by-point response to the 34 reviewer comments of the conditional acceptance, each quoted verbatim with the section and table where it is addressed |
| [`references.bib`](references.bib) | Bibliography of all versions |
| [`earlier/railnet_ieee_v3_8pages.tex`](earlier/railnet_ieee_v3_8pages.tex) / `.pdf` | The longer eight-page form of the same camera-ready text (a compilation table and a table of the RTL runs), for reference only; not for submission |
| [`earlier/railnet_ieee_v2.tex`](earlier/railnet_ieee_v2.tex) / `.pdf` | The submitted (reviewed) six-page version |
| [`earlier/railnet_ieee.tex`](earlier/railnet_ieee.tex) / `.pdf` | The first, longer version (eight pages) |

The new measurements behind the camera-ready version are produced by
`research/route_terms_by_class.py`, `research/projection_sensitivity.py`,
`research/table5_example.py`, `research/decode_trace.py` and `research/weight_special_values.py`
(results in `results/`). Every number comes from `results/` and the claims database
(`scripts/verify_all_claims.py`), with its evidence tier stated in the text.

    cd paper && latexmk -pdf railnet_ieee_v3.tex && latexmk -pdf response_to_reviewers.tex
    cd paper/earlier && latexmk -pdf railnet_ieee_v3_8pages.tex     # earlier versions read ../references.bib

The PDFs in `earlier/` are kept as they were built. Rebuilt today, the first two would differ
slightly from them: the camera-ready version shortened some author lists in `references.bib`.

Needs TeX Live with IEEEtran and TikZ (pgfplots for the first version) (Debian/Ubuntu:
`texlive-latex-recommended texlive-publishers texlive-pictures texlive-science latexmk`).

Authors: Ammar Negm (first author) and Mohamed Negm (corresponding author), both at the Arab Open
University, Muscat, Oman; the author block is in `railnet_ieee_v3.tex`. Before submission:
validate the PDF with IEEE PDF eXpress (Conference ID 71700X), check it against the official
SCIBT 2027 template and page limit, and upload it to the CMT portal (deadline 21 Dec 2026).
