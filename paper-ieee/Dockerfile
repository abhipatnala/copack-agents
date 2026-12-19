# TeX image for paper-ieee/main.tex (IEEEtran conference class, pdflatex + bibtex).
#
# Base: the public TeX Live image of the Island of TeX project, scheme "small",
# pinned by digest so that every build starts from the same files. The digest
# below is TeX Live 2026: the image that the tag latest-small named when it was
# pulled in October 2026.
# To move to a newer TeX Live, change the digest (docker pull
# texlive/texlive:latest-small, then docker image inspect) and rebuild.
ARG TEXLIVE_IMAGE=texlive/texlive@sha256:1148181ab83ba2366caca4c4b18e39246ef468bfc5049ac50fd9d48f7243e8c3
FROM ${TEXLIVE_IMAGE}

# Optional: a frozen package repository, for example the "tlnet-final" folder
# of a TeX Live historic archive once that year is frozen. Empty = the default
# CTAN mirror, which serves the current package versions of the same year.
ARG TLMGR_REPO=""

# What main.tex loads beyond scheme-small:
#   ieeetran                    IEEEtran.cls and IEEEtran.bst
#   cite booktabs microtype     \usepackage lines of main.tex
#   xcolor                      colour of the draft-status marks
#   pgf                         TikZ, for figures/architecture.tikz (Fig. 1)
#   psnfss times helvetic courier   Times, Helvetica and Courier, the fonts IEEEtran selects
#   collection-fontsrecommended     the remaining base fonts (math, cm-super)
RUN if [ -n "$TLMGR_REPO" ]; then tlmgr option repository "$TLMGR_REPO"; fi \
 && tlmgr update --self \
 && tlmgr install \
      ieeetran cite booktabs microtype xcolor pgf \
      psnfss times helvetic courier \
      collection-fontsrecommended \
 && kpsewhich IEEEtran.cls IEEEtran.bst cite.sty booktabs.sty microtype.sty xcolor.sty tikz.sty ptmr7t.tfm

WORKDIR /w
