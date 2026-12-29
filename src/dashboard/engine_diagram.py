"""2D colour-coded engine diagram.  OWNER: Prasanth (task R3).

draw_engine(alpha: dict, drift: dict, status: str) -> matplotlib Figure (or an SVG string)
Components left to right: Fan, LPC, HPC, Combustor, HPT, LPT. Colour each green / yellow / red.
Mapping of branches to components (docs/PROJECT_CONTEXT.md, section 6): temperature -> LPC, HPC, LPT; pressure -> HPC (and bypass);
speed -> Fan, HPC (core shaft); other -> Combustor, HPT, LPT. The branch with the largest alpha decides which components are highlighted;
the colour follows the health status.
"""


def draw_engine(alpha: dict, drift: dict, status: str):
    raise NotImplementedError
