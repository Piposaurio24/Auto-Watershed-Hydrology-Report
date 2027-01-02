"""Build docs/Auto_Watershed_Hydrology_Report_project_guide.pdf, the project guide.

    python docs/build_guide.py

Needs the packages in requirements.txt and the files saved by the scripts in scripts/. Draws its figures into docs/figures/
first. Rerun it after each step: update the STAGES list (step status, details, checkpoint notes), NEXT_ACTIONS and
anything in the sections that changed.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Flowable,
    Image,
    KeepTogether,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

from hydroreport import cover, hydro, rain

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "Auto_Watershed_Hydrology_Report_project_guide.pdf"
FIG_DIR = ROOT / "docs" / "figures"
FIG_COVER = FIG_DIR / "guide_hydrographs.png"
FIG_CN = FIG_DIR / "guide_curve_numbers.png"
FIG_STORMS = FIG_DIR / "guide_storm_shape.png"
FIG_BASINS = FIG_DIR / "test_basins.png"  # drawn by scripts/test_basins.py
FIG_TERRAIN = FIG_DIR / "terrain.png"  # drawn by scripts/terrain.py
FIG_WATERSHEDS = FIG_DIR / "watersheds.png"  # drawn by scripts/watersheds.py
FIG_HYPSOMETRIC = FIG_DIR / "hypsometric.png"  # drawn by scripts/morphometrics.py
FIG_COVER_MAP = FIG_DIR / "land_cover.png"  # drawn by scripts/landcover.py
FIG_SOILS = FIG_DIR / "soils.png"  # drawn by scripts/soils.py
FIG_CN_MAP = FIG_DIR / "curve_numbers.png"  # drawn by scripts/curve_numbers.py
FIG_RAIN = FIG_DIR / "storms.png"  # drawn by scripts/storms.py
FIG_TRAVEL = FIG_DIR / "travel_time.png"  # drawn by scripts/travel_time.py
FIG_FLOODS = FIG_DIR / "floods.png"  # drawn by scripts/floods.py
FIG_CHOICES = FIG_DIR / "flood_choices.png"  # drawn by scripts/floods.py
SAVED = ROOT / "data" / "test_basins"
REPO = "https://github.com/Piposaurio24/Auto-Watershed-Hydrology-Report"
BOARD = "https://claude.ai/artifact/C7EDRaw2Ki4ikWWhmCinED"

INK = colors.HexColor("#191919")
INK_2 = colors.HexColor("#666666")
RULE = colors.HexColor("#e7e7e7")
ACCENT = colors.HexColor("#257de0")
TINT = colors.HexColor("#f3f7fd")
PLANNED = colors.HexColor("#b5b5b5")

# --- the demonstration basin -------------------------------------------------
# Made up, for the figures only. Its rainfall is real: Atlas 14 at Big Arroyo.

DEMO_AREA, DEMO_CN, DEMO_TC = 5.0, 74, 1.5  # sq mi, curve number, hours
DEMO_GAUGE = "07120620"


def demo_flow(years: int, shape: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hours, cumulative rain (in) and flow (cfs) for the demonstration basin in one storm."""
    table = pd.read_csv(SAVED / "rain.csv", dtype={"gauge": str})
    depths = table[(table.gauge == DEMO_GAUGE) & (table.years == years)].sort_values("hours").depth_in.to_numpy()
    step = hydro.STEP
    hours = np.arange(0, 24 + step / 2, step)
    fallen = depths[-1] * (rain.type_ii(hours) if shape == "type_ii" else rain.centred(hours, rain.smooth(depths)))
    flow = hydro.hydrograph(fallen, DEMO_AREA, DEMO_CN, DEMO_TC, step)
    return np.arange(len(flow)) * step, fallen, flow


# --- figures -----------------------------------------------------------------


def _aspect(path: Path) -> float:
    """Height over width of an image file, to place it in the guide undistorted."""
    rows, cols = plt.imread(str(path)).shape[:2]
    return rows / cols


def _style_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors="#666666", labelsize=8)


def draw_cover_figure() -> dict[int, float]:
    """Rain above, flow below, for three storms on the demonstration basin. Returns each storm's peak."""
    fig, (top, ax) = plt.subplots(2, 1, figsize=(7.4, 4.5), dpi=220, sharex=True, height_ratios=(1, 2.6))
    peaks = {}
    for years, shade in ((100, "#174f91"), (10, "#257de0"), (2, "#8fbaf0")):
        t, fallen, flow = demo_flow(years, "atlas14")
        peaks[years] = float(flow.max())
        ax.plot(t, flow, color=shade, lw=2, label=f"{years}-year storm: peak {flow.max():,.0f} cfs")
        if years == 100:
            n = round(0.5 / (t[1] - t[0]))
            half_hours = fallen[::n]
            top.bar(t[: len(fallen)][::n][1:] - 0.25, np.diff(half_hours) / 0.5, width=0.46, color="#174f91")
    top.invert_yaxis()
    top.set_ylabel("Rain (in/h)", fontsize=8.5, color="#666666")
    top.text(6.2, 2.6, "100-year storm, by half hour", fontsize=8, color="#666666")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    ax.set_xlim(6, 24)
    ax.set_ylim(0, None)
    ax.set_xlabel("Hours from the start of the storm", fontsize=8.5, color="#666666")
    ax.set_ylabel("Flow at the outlet (cfs)", fontsize=8.5, color="#666666")
    for a in (top, ax):
        _style_axes(a)
    fig.tight_layout()
    fig.savefig(FIG_COVER)
    plt.close(fig)
    return peaks


def draw_curve_number_figure() -> None:
    """Runoff against rain for a few curve numbers."""
    fig, ax = plt.subplots(figsize=(7.4, 3.2), dpi=220)
    p = np.linspace(0, 6, 300)
    labels = {98: "98  pavement", 85: "85", 74: "74", 62: "62  good range, B soil", 48: "48"}
    for (cn, label), shade in zip(labels.items(), ("#0f3763", "#174f91", "#257de0", "#5b9ce8", "#8fbaf0"), strict=True):
        q = hydro.runoff(p, cn)
        ax.plot(p, q, color=shade, lw=2)
        ax.text(6.06, q[-1], label, fontsize=8, va="center", color="#191919")
    ax.set_xlim(0, 7.4)
    ax.set_xticks(range(7))
    ax.set_ylim(0, 6)
    ax.set_xlabel("Rain in the storm (in)", fontsize=8.5, color="#666666")
    ax.set_ylabel("Runoff (in)", fontsize=8.5, color="#666666")
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(FIG_CN)
    plt.close(fig)


def draw_storm_figure() -> tuple[float, float]:
    """Two ways to spread the same 100-year depth, and the flood each makes. Returns the two peaks."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 3.0), dpi=220)
    peaks = []
    for shape, name, color in (("type_ii", "Type II", "#257de0"), ("atlas14", "Atlas 14 at the site", "#c4472b")):
        t, fallen, flow = demo_flow(100, shape)
        left.plot(t[: len(fallen)], fallen, color=color, lw=2, label=name)
        right.plot(t, flow, color=color, lw=2, label=f"{flow.max():,.0f} cfs")
        peaks.append(float(flow.max()))
    left.legend(fontsize=8, frameon=False, loc="upper left")
    right.legend(fontsize=8, frameon=False, loc="upper right", title="Peak", title_fontsize=8)
    left.set_ylabel("Rain so far (in)", fontsize=8.5, color="#666666")
    right.set_ylabel("Flow (cfs)", fontsize=8.5, color="#666666")
    for a in (left, right):
        a.set_xlabel("Hours", fontsize=8.5, color="#666666")
        a.set_xlim(8, 18)
        a.set_ylim(0, None)
        _style_axes(a)
    fig.tight_layout()
    fig.savefig(FIG_STORMS)
    plt.close(fig)
    return peaks[0], peaks[1]


# --- fonts and styles ------------------------------------------------------


def _register_fonts() -> tuple[str, str, str]:
    fonts = Path("C:/Windows/Fonts")
    faces = {"Sans": "segoeui.ttf", "Sans-Bold": "segoeuib.ttf", "Sans-Italic": "segoeuii.ttf"}
    if all((fonts / f).exists() for f in faces.values()):
        for name, f in faces.items():
            pdfmetrics.registerFont(TTFont(name, str(fonts / f)))
        pdfmetrics.registerFontFamily(
            "Sans", normal="Sans", bold="Sans-Bold", italic="Sans-Italic", boldItalic="Sans-Bold"
        )
        return "Sans", "Sans-Bold", "Sans-Italic"
    return "Helvetica", "Helvetica-Bold", "Helvetica-Oblique"


REG, BOLD, ITAL = _register_fonts()

S = {
    "title": ParagraphStyle("title", fontName=BOLD, fontSize=26, leading=32, textColor=INK, spaceAfter=10),
    "subtitle": ParagraphStyle("subtitle", fontName=REG, fontSize=13, leading=18, textColor=INK_2, spaceAfter=4),
    "h1": ParagraphStyle(
        keepWithNext=1, name="h1", fontName=BOLD, fontSize=17, leading=22, textColor=INK, spaceBefore=6, spaceAfter=8
    ),
    "h2": ParagraphStyle(
        "h2", fontName=BOLD, fontSize=12.5, leading=17, textColor=INK, spaceBefore=10, spaceAfter=4, keepWithNext=1
    ),
    "stage": ParagraphStyle(
        "stage", fontName=BOLD, fontSize=14, leading=19, textColor=INK, spaceBefore=14, spaceAfter=8
    ),
    "body": ParagraphStyle("body", fontName=REG, fontSize=10.5, leading=15, textColor=INK, spaceAfter=6),
    "small": ParagraphStyle("small", fontName=REG, fontSize=9, leading=12.5, textColor=INK_2, spaceAfter=4),
    "cell": ParagraphStyle("cell", fontName=REG, fontSize=9, leading=12, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName=BOLD, fontSize=9, leading=12, textColor=INK),
    "box": ParagraphStyle("box", fontName=REG, fontSize=8.3, leading=10.5, textColor=INK, alignment=TA_CENTER),
    "boxb": ParagraphStyle("boxb", fontName=BOLD, fontSize=9.3, leading=12, textColor=INK, alignment=TA_CENTER),
    "eq": ParagraphStyle("eq", fontName=REG, fontSize=10.5, leading=16, textColor=INK, leftIndent=24, spaceAfter=6),
    "code": ParagraphStyle(
        "code",
        fontName="Courier",
        fontSize=8.8,
        leading=12,
        textColor=INK,
        leftIndent=8,
        backColor=colors.HexColor("#f5f5f5"),
        borderPadding=(6, 6, 6, 6),
        spaceBefore=4,
        spaceAfter=10,
    ),
}


INDEX_LEVEL = {"h1": 0, "h2": 1, "stage": 1, "step": 2}


class Heading(Paragraph):
    """A heading that adds itself to the contents page and to the PDF viewer's bookmarks when it is drawn."""

    def __init__(self, text: str, style: str):
        super().__init__(text, S["h2" if style == "step" else style])
        self.level = INDEX_LEVEL[style]
        self.entry = text

    def draw(self) -> None:
        key = "".join(c if c.isalnum() else "-" for c in self.entry)
        self.canv.bookmarkHorizontal(key, 0, self.height + 12)
        self.canv.addOutlineEntry(self.entry, key, self.level, closed=self.level > 0)
        self.canv._doctemplate.notify("TOCEntry", (self.level, self.entry, self.canv.getPageNumber(), key))
        super().draw()


def P(text: str, style: str = "body") -> Paragraph:
    return Heading(text, style) if style in INDEX_LEVEL else Paragraph(text, S[style])


def contents() -> list:
    """The clickable index. Its page numbers come from the headings, so the guide is built more than once."""
    toc = TableOfContents()
    toc.dotsMinLevel = 0
    toc.tableStyle = TableStyle(
        [(f"{side}PADDING", (0, 0), (-1, -1), 0) for side in ("LEFT", "RIGHT", "TOP", "BOTTOM")]
    )
    toc.levelStyles = [
        ParagraphStyle("toc0", fontName=BOLD, fontSize=10.5, leading=14, textColor=INK, spaceBefore=6),
        ParagraphStyle("toc1", fontName=REG, fontSize=9.5, leading=14.5, textColor=INK, leftIndent=14),
        ParagraphStyle("toc2", fontName=REG, fontSize=9.5, leading=14.5, textColor=INK_2, leftIndent=28),
    ]
    return [Anchor(), Paragraph("Contents", S["h1"]), P("Click a line to go to it.", "small"), toc, PageBreak()]


class Anchor(Flowable):
    """Marks the contents page, for the link at the foot of every page."""

    def wrap(self, *_) -> tuple[float, float]:
        return 0, 0

    def draw(self) -> None:
        self.canv.bookmarkHorizontal("contents", 0, 40)
        self.canv.addOutlineEntry("Contents", "contents", 0)


def code(text: str) -> str:
    return f"<font face='Courier'>{text}</font>"


def bullets(items: list[str], style: str = "body") -> ListFlowable:
    return ListFlowable(
        [ListItem(P(i, style), leftIndent=12, bulletColor=INK_2) for i in items],
        bulletType="bullet",
        start="•",
        leftIndent=12,
        bulletFontName=REG,
        bulletFontSize=9,
    )


def table(rows: list[list[str]], widths: list[float], header: bool = True) -> Table:
    data = [[P(c, "cellb" if (header and r == 0) else "cell") for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        style += [("LINEBELOW", (0, 0), (-1, 0), 1, INK_2)]
    t.setStyle(TableStyle(style))
    return t


def callout(text: str) -> Table:
    t = Table([[P(text, "body")]], colWidths=[6.5 * inch])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), TINT),
                ("LINEBEFORE", (0, 0), (0, -1), 3, ACCENT),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return t


STATUS = {
    "done": ("Done", ACCENT, "#257de0"),
    "progress": ("In progress", colors.HexColor("#8fbaf0"), "#257de0"),
    "planned": ("Planned", PLANNED, "#888888"),
}


def step(number: int, title: str, status: str, what: str, details: list[str]) -> list:
    label, badge, label_color = STATUS[status]
    head = Table(
        [
            [
                P(f"<font color='#ffffff'><b>{number}</b></font>", "boxb"),
                Heading(f"{number}. {title}", "step"),
                P(f"<font color='{label_color}'>{label}</font>", "small"),
            ]
        ],
        colWidths=[0.36 * inch, 5.29 * inch, 0.85 * inch],
    )
    head.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, 0), badge),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (1, 0), (1, 0), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    return [KeepTogether([head, Spacer(1, 4), P(what), bullets(details)]), Spacer(1, 6)]


def checkpoint(title: str, items: list[str], status: str) -> list:
    """A stage's gray checkpoint: don't move on until every item is true."""
    body = [P(f"<b>{title}</b>", "cell"), bullets(items, "cell"), P(status, "small")]
    t = Table([[body]], colWidths=[6.5 * inch])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f2f2f2")),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return [KeepTogether([t]), Spacer(1, 14)]


def listing(text: str) -> Paragraph:
    """A code block; keeps line breaks and indentation."""
    safe = text.strip("\n").replace("&", "&amp;").replace("<", "&lt;").replace(" ", "&nbsp;").replace("\n", "<br/>")
    return Paragraph(safe, S["code"])


def pipeline_diagram() -> Table:
    boxes = [  # (name, description, built yet?)
        ("Terrain", "Get and clean<br/>the DEM", True),
        ("Watershed", "Outline, streams,<br/>shape", True),
        ("Ground", "Cover, soils,<br/>curve number", True),
        ("Storm", "Rain depth<br/>and timing", True),
        ("Flood", "Tc, runoff,<br/>hydrograph", True),
        ("Report", "Tables, maps,<br/>document", False),
    ]
    row = []
    for i, (name, desc, _) in enumerate(boxes):
        row.append([P(name, "boxb"), P(desc, "box")])
        if i < len(boxes) - 1:
            row.append(P("<font size='14' color='#666666'>→</font>", "boxb"))
    widths = [0.2 * inch if i % 2 else 0.92 * inch for i in range(len(row))]
    t = Table([row], colWidths=widths, rowHeights=[0.8 * inch])
    style = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
    ]
    for j, (_, _, built) in enumerate(boxes):
        i = 2 * j
        style += [
            ("BOX", (i, 0), (i, 0), 1.2 if built else 0.8, ACCENT if built else INK_2),
            ("BACKGROUND", (i, 0), (i, 0), TINT if built else colors.HexColor("#fafafa")),
        ]
    t.setStyle(TableStyle(style))
    return t


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont(REG, 8.5)
    canvas.setFillColor(INK_2)
    canvas.drawString(inch, 0.6 * inch, "Auto Watershed Hydrology Report · project guide")
    canvas.drawRightString(letter[0] - inch, 0.6 * inch, f"Page {doc.page}")
    if doc.page > 1:
        canvas.setFillColor(ACCENT)
        canvas.drawCentredString(letter[0] / 2, 0.6 * inch, "Contents")
        box = (letter[0] / 2 - 30, 0.6 * inch - 6, letter[0] / 2 + 30, 0.6 * inch + 12)
        canvas.linkAbsolute("Contents", "contents", box)
    canvas.restoreState()


# --- the build log -----------------------------------------------------------
# The plan's 16 steps in 5 stages, each stage ending in a checkpoint, as on the
# project whiteboard. Step: (number, title, status, what, details), where status
# is "done", "progress" or "planned". When a step is worked on, add what was
# decided, what was found and what is still to do.

STAGES = [
    {
        "title": "Stage 1 · Theory, scope and repo (week 1)",
        "steps": [
            (
                1,
                "Refresh the method",
                "progress",
                "Go back over how the NRCS turns rain into a flood, and write down each equation, its source and its "
                f"limits in {code('docs/method.md')}.",
                [
                    "<b>Drafted:</b> the notes cover runoff, curve numbers, rainfall, time of concentration, the unit "
                    "hydrograph and what the results are checked against. Every equation in them was compared with TR-55 "
                    "or the handbook chapter it comes from.",
                    "<b>Finding:</b> the handbook says to stop using the Type II storm with Atlas 14 rainfall, which the "
                    "plan had called for. See step 10.",
                    "<b>Finding:</b> TR-55 lets sheet flow run 300 ft; the 2010 handbook cut that to 100 ft. The plan "
                    "already uses 100.",
                    "<b>Finding:</b> TR-55 has a separate curve number table for semiarid land (2-2d). The usual "
                    "grassland row is meant for humid regions.",
                    "<b>Still to do:</b> read handbook chapters 9 and 10, and read the notes through until you could "
                    "explain each equation without them.",
                ],
            ),
            (
                2,
                "Fix scope and test basins",
                "done",
                "Decide what version 1 will and won't do, and pick two or three gauged Colorado basins to prove it on.",
                [
                    f"<b>Scope:</b> {code('docs/scope.md')} sets the limits and lists the 9 tables and 8 figures the report "
                    "must contain.",
                    "<b>How they were chosen:</b> 381 Colorado stream gauges have 0.5 to 20 square miles above them. The "
                    "ones with long records were compared on length, regulation and land cover.",
                    "<b>Chosen:</b> one plains, one forest and one suburban basin, so that a method that only suits one "
                    "kind of land shows it. The table and figure below describe them.",
                    f"<b>Saved:</b> {code('scripts/test_basins.py')} keeps each basin's StreamStats outline, yearly peaks, "
                    f"rainfall and regression floods in {code('data/test_basins/')}. StreamStats' areas are within 3% of "
                    "the USGS's published ones.",
                    "<b>Problem:</b> the StreamStats service that measures a basin's characteristics was failing on December "
                    "31, 2026. The equations' inputs come from the two USGS reports behind them instead. For Lena Gulch, "
                    "which is in neither, rain and clay content were worked out from NOAA and USDA data. The same "
                    "calculation gives 3.82 in and 26.0% for Big Arroyo, exactly as published, and 3.91 in and 22.2% for "
                    "Rock Creek, against 3.91 and 22.8%.",
                    "<b>Finding:</b> Big Arroyo's floods shrank. Its median yearly peak was 317 cfs through 1999 and 1.3 cfs "
                    "since. This matters in step 13.",
                ],
            ),
            (
                3,
                "Set up the repo",
                "done",
                "Create the package, the environment, the study files and automatic testing.",
                [
                    f"<b>Done:</b> the {code('hydroreport')} package, exact versions in {code('requirements.txt')}, one YAML "
                    f"file per study in {code('studies/')}, the tests, and this guide with its build script.",
                    "<b>Study files:</b> each gives the outlet, the map projection and the storms. A misspelled option or "
                    "swapped coordinates stop the program with a message instead of being ignored.",
                    "<b>Decided: WhiteboxTools, not pysheds.</b> On Python 3.15 pysheds spent over a minute compiling just "
                    "to load, and WhiteboxTools takes a third of a second. It also has a longest flow path tool. A test "
                    "proves it on a small valley whose answer is known.",
                    f"<b>Repository:</b> <link href='{REPO}' color='#257de0'>Piposaurio24/Auto-Watershed-Hydrology-Report"
                    "</link>. GitHub Actions runs ruff and the tests on every push.",
                    "<b>Checked:</b> the first push passed on GitHub, on Linux with Python 3.13.",
                ],
            ),
        ],
        "checkpoint": (
            "Checkpoint 1",
            [
                "Method notes written",
                "Test basins chosen, with their StreamStats areas and peaks saved",
                "CI is green",
            ],
            "Where it stands: met. The notes still need the reading listed in step 1.",
        ),
    },
    {
        "title": "Stage 2 · Terrain and delineation (weeks 1–2)",
        "steps": [
            (
                4,
                "Get and prepare the DEM",
                "done",
                "Download the ground's elevation around the outlet and make it fit for tracing water.",
                [
                    f"<b>Done:</b> {code('src/hydroreport/dem.py')} reads a 15-mile box of USGS 3DEP elevation around the "
                    "outlet, about 10 m a cell, turns it into a map in feet with 30 ft cells, and makes it drain. Results are "
                    f"kept in {code('data/cache/')}, so a second run downloads nothing.",
                    "<b>Checked:</b> the ground at each outlet is within 10 ft of the gauge's published elevation, no false "
                    "pits are left, and every basin sits at least 1.9 miles inside its box. The table below has the numbers.",
                    "<b>Breach before filling.</b> A road embankment looks like a dam to the program. Cutting through it, "
                    "as its culvert does, disturbs the ground less than filling the valley behind it. Under half a percent "
                    "of each basin's cells changed.",
                    "<b>Finding: a quarry in Lena Gulch.</b> An open pit about 187 ft deep collects the water of some 227 "
                    "acres, 4% of the basin. To drain it, the program cut a trench up to 195 ft deep that doesn't exist. In "
                    "reality that water probably stays in the pit. Step 5 has to decide whether those acres count.",
                    "<b>So large edits are now reported.</b> The program lists every place it changed by more than 20 ft. The "
                    "only one in Rock Creek is a false hole a few cells wide, which does no harm.",
                    "<b>Problem solved:</b> WhiteboxTools misreads, without any error, files saved with a common compression "
                    "setting (a “predictor”), and the first drained terrain was garbage. The files no longer use it, and the "
                    "program now stops if WhiteboxTools doesn't read back exactly what was written.",
                    "<b>Problem solved:</b> some pits came back after draining, because the slopes given to flat ground are "
                    "too slight for ordinary 32-bit numbers. The drained terrain is saved in 64 bits.",
                    "<b>Left for step 6:</b> average slopes come out 8% to 11% steeper than the USGS published. Step 6 explains "
                    "most of it.",
                ],
            ),
            (
                5,
                "Delineate the watershed",
                "done",
                "Trace every cell that drains to the outlet, and with it the streams and the longest flow path.",
                [
                    f"<b>Done:</b> {code('src/hydroreport/delineate.py')} moves the outlet onto its stream, then follows the "
                    "water uphill. Each cell drains to its steepest neighbor of eight (D8). The table and map below "
                    "show the result.",
                    "<b>Checked:</b> on made-up ground the basin is right to the cell. On the real ones, a second version of the "
                    "flow directions agreed on every cell, and the raw flow path lengths of Rock Creek and Lena Gulch match "
                    "WhiteboxTools' own.",
                    "<b>Two basins agree with StreamStats:</b> Rock Creek within 0.2% and Big Arroyo within 2%.",
                    "<b>Lena Gulch misses the 5% target.</b> It comes out 6.3% smaller than StreamStats, and 9% smaller than the "
                    "USGS's published 9.06 square miles. Most of the missing land is in the suburbs and along the "
                    "highways, where the ground itself carries water away from the gauge. Streets and storm "
                    "drains may carry it back, but the terrain doesn't show them. The result wasn't adjusted to fit. <b>Decided:</b> accept it, and state it as a limit of using terrain in a town.",
                    "<b>Finding: breaching was essential.</b> With pits only filled, Lena Gulch's watershed shrinks to 0.22 "
                    "square miles, because road embankments act as ridges. How far a cut may reach, from 600 to 9,000 ft, "
                    "makes no difference.",
                    "<b>The quarry:</b> 227 acres of Lena Gulch drain into it, so 7.89 of its 8.24 square miles can reach the "
                    "gauge. The pit holds about 3,050 acre-feet. All of the 100-year rain on those acres would be 89, so it "
                    "can't spill over. Both areas are reported. <b>Decided:</b> those acres stay out of the flood.",
                    "<b>The outlet moves to the nearest stream,</b> not the largest within 100 m as planned, since the largest "
                    "can be a bigger river next door. The program warns when another sizable stream is that close. Lena "
                    "Gulch has one, draining 0.57 square miles. It joins about 530 ft below the gauge, so it stays out.",
                ],
            ),
            (
                6,
                "Morphometrics",
                "done",
                "Measure the basin's size, shape and steepness.",
                [
                    f"<b>Done:</b> {code('src/hydroreport/morph.py')} measures area, perimeter, relief, compactness, the "
                    "longest flow path and its slope between 10% and 85% of its length, the ground's average slope and the "
                    "hypsometric curve. The table and figure below show them.",
                    "<b>Checked against the USGS:</b> mean elevations are within 10 ft of the published ones, and 75.2% of Rock "
                    "Creek lies above 7,500 ft, against 75.7%.",
                    "<b>Edges made of square cells are too long,</b> by up to 41%. Dropping the corners that stray less than 45 ft "
                    "from a straight line brings circles and rectangles of known size within 1%.",
                    "<b>Flow paths zigzag too.</b> Measured cell to cell they come out 3% to 10% longer than the same stretch of "
                    "the USGS's mapped streams. Smoothed the same way, they are between 3% short and 4% long.",
                    "<b>Flow paths follow the mapped streams:</b> below the steep top fifth, at least 99% of the way lies within "
                    "200 ft of one in Big Arroyo and Rock Creek, and 81% in Lena Gulch.",
                    "<b>Mostly explained: our slopes are steeper</b> than the USGS's (6.7% against 6.1%, 52.0% against 48.2%). "
                    "Average slope depends on how much detail the terrain has. With cells twice as wide ours are 6.3% and "
                    "49.3%. The USGS used 10 m data from about 2007, and the likely reason is that it was smoother.",
                    "<b>What it says:</b> Rock Creek is by far the steepest. Lena Gulch is long and thin, and most of it lies low, "
                    "below a small steep top, so its curve sags.",
                ],
            ),
        ],
        "checkpoint": (
            "Checkpoint 2",
            [
                "Areas within 5% of StreamStats for every test basin",
                "Flow path and streams look right on a map",
                "Morphometrics table exports",
            ],
            "Where it stands: met, with one exception. Lena Gulch's area is 6.3% low, accepted for the reason in "
            "step 5.",
        ),
    },
    {
        "title": "Stage 3 · Curve number from land cover and soils (weeks 2–3)",
        "steps": [
            (
                7,
                "Land cover",
                "done",
                "Find what covers the ground, and match each kind to a row of TR-55's tables.",
                [
                    f"<b>Done:</b> {code('src/hydroreport/cover.py')} downloads the NLCD 2021 land cover and impervious surface, "
                    "lays them on the terrain's cells and matches each class to a TR-55 row. The table and map below show them.",
                    "<b>Checked:</b> the shares agree with a separate count on the original 30 m cells. The curve numbers typed "
                    "from TR-55 match its text and that of handbook chapter 9, which repeats them.",
                    "<b>Finding: “shrubland” isn't one thing.</b> LANDFIRE, the federal vegetation map, puts more than half of Big "
                    "Arroyo's under juniper. Rock Creek's is a mix of pine, oak and juniper, with Gambel oak the main shrub. In Lena Gulch, satellite "
                    "estimates give 14% shrubs among some 60% grass. On group C soil in good condition their curve numbers are "
                    "61, 41 and 74, so each study names its own row.",
                    "<b>Forest:</b> Rock Creek's pine and fir use TR-55's “Woods”, made for wetter regions, because its "
                    "semiarid table has no row for them. That one choice covers 93% of the basin.",
                    "<b>Fair condition at Big Arroyo was tested.</b> TR-55 calls range good above 70% ground cover. Satellite "
                    "estimates for 1986–2024 put the grassland at 66% to 84%, with a median of 75.5%, and above 70% in 34 of the 39 "
                    "years. Their error is about 10 points, so the measurements lean toward good without settling it. On the "
                    "C and D soils that cover most of it, fair gives 29% and 13% more runoff than good from the 100-year rain.",
                    "<b>Decided:</b> first to keep fair, the cautious side. Step 9 then found how to use the measurement itself.",
                    "<b>Pavement is counted once.</b> Developed land takes its paved share from the impervious layer, at CN 98, and "
                    "the rest counts as lawn in good condition. TR-55's own urban rows, which already include pavement, aren't used.",
                ],
            ),
            (
                8,
                "Soils",
                "done",
                "Find how fast the ground absorbs water: hydrologic groups A (fast) to D (slow).",
                [
                    f"<b>Done:</b> {code('src/hydroreport/soils.py')} downloads the USDA's soil survey (SSURGO) for the basin and "
                    "lays it on the terrain's cells. The table and map below show the groups.",
                    "<b>Checked:</b> the area under each group agrees with the USDA server's own calculation.",
                    "<b>Finding: one group per map unit hides soils.</b> Most units are mixtures. The usual shortcut, the "
                    "dominant group, calls 98.5% of Rock Creek group D. Counting every soil by its share, 19% is group B, "
                    "deeper soil among the bare rock. In forest that lowers the curve number by about 4. The program counts "
                    "every soil, and keeps the dominant group for comparison.",
                    "<b>Finding: a seam in Rock Creek.</b> The straight line on the map is where the El Paso County survey meets the "
                    "Pikes Peak one. They describe the same hills differently: east of it about a third is group B, west "
                    "of it about a tenth. The ground doesn't change at the line, so the basin's true mix is uncertain.",
                    "<b>Rules:</b> double groups such as A/D count as D, since nothing says the land is drained. Soils with no group, "
                    "such as “Urban land”, are left out of a unit's mix. Water and clay pits take the nearest "
                    "unit's soil: 0.1% of Lena Gulch, nothing elsewhere.",
                ],
            ),
            (
                9,
                "Composite curve number",
                "done",
                "Give each cell a curve number from its cover and soil, then average by area.",
                [
                    f"<b>Done:</b> {code('src/hydroreport/cn.py')} gives every cell its curve number and averages them over the "
                    "land that reaches the outlet: 76.0 for Big Arroyo, 70.8 for Rock Creek and 82.3 for Lena Gulch.",
                    "<b>Checked:</b> separate code, reading 40,000 random points per basin from the original soil polygons and "
                    "30 m land cover, gives 76.0, 70.8 and 82.2. Three worked examples in the handbook come out right.",
                    "<b>Finding: how you average matters.</b> Most programs average the curve numbers, then work out the runoff "
                    "once. The handbook (chapter 10) says that working out each part's runoff and averaging that “always "
                    "gives the correct result”. In the 2-year storm the second way gives 27% more at Lena Gulch and 32% "
                    "more at Rock Creek; in the 100-year, 3% to 4%. <b>Decided:</b> the second.",
                    "<b>Finding: Big Arroyo's measured cover has its own curve number.</b> Chapter 9 draws curve numbers against "
                    "ground cover, and the table's fair and good rows are that graph at 50% and 85%. At the measured "
                    "75.5% of the grassland the basin comes to 76.0, near good (74.6) and well below fair (81.8). "
                    "Fair gives 21% more runoff than the measured cover in the 100-year storm, and 49% more in the 2-year. <b>Decided:</b> the measured cover, with fair shown as the cautious case.",
                    "<b>Group A rule:</b> the semiarid table has no group A values, so group B's are used, which errs toward more "
                    "runoff. It touches 3% of Lena Gulch and less elsewhere, and is worth less than one curve number.",
                    "<b>Pavement drains straight to the streams</b> in these numbers. If all of Lena Gulch's drained onto lawns "
                    "first, its curve number would be 79.4.",
                    "<b>Rock Creek is uncertain.</b> Its two soil surveys give 66.6 east of the seam and 73.0 west of it.",
                ],
            ),
        ],
        "checkpoint": (
            "Checkpoint 3",
            [
                "CN map and table for every test basin",
                "Composite CN within the range you'd expect for that land use",
                "Every assumption logged",
            ],
            "Where it stands: met.",
        ),
    },
    {
        "title": "Stage 4 · Rainfall, runoff and hydrographs (weeks 3–5)",
        "steps": [
            (
                10,
                "Design rainfall",
                "done",
                "Look up how much rain falls in 24 hours, from the 2- to the 100-year storm, and spread it over the day.",
                [
                    f"<b>Done:</b> {code('src/hydroreport/rain.py')} averages NOAA Atlas 14 over the basin and builds a 24-hour storm "
                    "for each return period. The table and figure below show them.",
                    "<b>Checked:</b> the storm is built by the NRCS's own recipe (handbook chapter 4). Fed the handbook's example "
                    "for Columbus, Ohio, it gives the printed table.",
                    "<b>Decided: the site's own storm, not Type II.</b> The plan named Type II. The handbook "
                    "(chapter 4, page 4-27) concludes that its use should “be discontinued in areas covered by NOAA "
                    "Atlas 14 data”, and Colorado is covered. The last figure below shows what is at stake. Type II stays as an "
                    "option, since older studies and many reviewers still use it.",
                    "<b>Smoothed first.</b> Atlas 14 works out each duration by itself, so they don't fit together evenly. The "
                    "handbook recommends smoothing them. The 1-hour and 24-hour depths stay the same, and the others move by "
                    "up to 10%.",
                    "<b>Decided: reduced for area.</b> A storm's average over a basin is less than its depth at a point. Atlas 14's "
                    "manual points to the Weather Bureau's 1950s curves. At Big Arroyo they take 5% off the wettest hour and "
                    "1% off the day; at the smaller two, about 2% and under 1%. It can be turned off.",
                    "<b>Finding: the rain itself is uncertain.</b> NOAA's 90% range for Big Arroyo's 100-year day is 3.4 to 6.1 "
                    "inches around 4.56. That outweighs every choice made here.",
                    "<b>Watch for:</b> NOAA is preparing Atlas 15, which will replace Atlas 14. Check for it before reusing the program.",
                ],
            ),
            (
                11,
                "Time of concentration",
                "done",
                "Work out how long water takes from the farthest point to the outlet.",
                [
                    f"<b>Done:</b> {code('src/hydroreport/tc.py')} follows each basin's longest flow path, as a thin sheet over the "
                    "ground, then in rills, then in the channel, and adds the times: 3.8 hours at Big Arroyo, 3.0 at Rock "
                    "Creek and 2.8 at Lena Gulch. Most of it is spent in the channel.",
                    "<b>Checked:</b> the equations give the handbook's printed examples (chapter 15).",
                    "<b>Channel size is estimated,</b> since a 10 m DEM can't show it: published curves give the width and depth of a "
                    "full channel from the area it drains (Bieger and others, 2015). Against USGS measurements of full flow "
                    "they come close: 31 feet wide for a measured 32 at Big Arroyo, and 13 for 14.5 at Rock Creek.",
                    "<b>Roughness depends on the stream.</b> Steep, rocky mountain streams are far rougher than handbook "
                    "tables suggest, so they use an equation measured on Colorado streams (Jarrett, 1985). It was made on "
                    "slopes up to 4%, and most of Rock Creek is steeper, so steeper reaches keep the roughness of 4%. Plains "
                    "and town channels use n = 0.04.",
                    "<b>The cross-check disagrees.</b> The handbook's lag equation gives 5.6, 1.6 and 2.1 hours. In a trial, using it "
                    "instead would cut Big Arroyo's 100-year peak by 29%, and raise Rock Creek's by 60% and Lena Gulch's by 24%.",
                    "<b>Finding: Rock Creek's own floods favor the slower answer.</b> The longer water takes to arrive, the "
                    "wider the flood. The narrowest there stayed above half its peak for 2.2 hours, which allows a time of "
                    "concentration of up to about 2.8 hours. With the lag equation's 1.6, a short burst "
                    "would give a flood 1.2 hours wide, and none of the 12 was that narrow.",
                    "<b>Finding: Lena Gulch's sharpest floods are faster than the model.</b> Six of its eight largest stayed above "
                    "half their peak for 0.8 to 1.7 hours, which points to about 2 hours or less. They rose to it from half in "
                    "5 to 35 minutes, so they probably came from storms over the paved lower part, which takes 1.0 hour to cross. One number for the whole basin hides that. "
                    "Step 13 should test splitting it in two.",
                    "<b>Watch for:</b> Big Arroyo's result rests on its assumed roughness: 3.1 hours with n = 0.03, 4.5 with 0.05. "
                    "Its gauge kept only daily flows, so flood timing can't settle it.",
                    "<b>Finding:</b> Kirpich, the cross-check the plan named, gives 3.2, 0.9 and 1.3 hours. It was fitted to farm "
                    "basins of 1.25 to 112 acres, and these have 4,000 to 10,000, so it is only listed.",
                ],
            ),
            (
                12,
                "Runoff and hydrographs",
                "done",
                "Turn rain into runoff, and runoff into flow at the outlet over time.",
                [
                    f"<b>Done:</b> {code('src/hydroreport/hydro.py')} works out the flood from each design storm, 2- to 100-year: "
                    "its peak, when it comes, its volume and the whole curve of flow. The 100-year peaks are 5,590, 2,750 and "
                    "3,920 cfs.",
                    "<b>Checked against the handbook:</b> it reproduces the worked example of chapter 16, from rain gauge chart to "
                    "flood. That example caught a mistake: every flood came one time step late, with the right peak. It is fixed.",
                    "<b>Checked two more ways:</b> a separate calculation, looping over every minute, gives the same peaks. TR-55's "
                    "graphical method, fed the same Type II storm, agrees within 4%. Each flood holds exactly the water that ran off.",
                    "<b>One-minute steps.</b> The handbook allows steps of about 15 to 30 minutes here. Steps of 15 minutes gave peaks 4 to 5% "
                    "too low, only because of the step.",
                    "<b>Finding: these floods are well above the gauges'.</b> The gauge records put the 100-year flood at 2,560 cfs on Big "
                    "Arroyo and 1,430 on Rock Creek, about half. The 2-year floods are 15 and 9 times too high. Nothing was adjusted "
                    "to close the gap. Step 13 examines it.",
                    "<b>Finding: how wet the ground is matters most, along with the rain.</b> The method assumes average wetness. With "
                    "dry ground, the peaks at Big Arroyo and Rock Creek fall within a quarter of the gauges' from the 10-year storm up. Dry "
                    "ground is common in this climate, so it may be part of the reason. It stays a clue: choosing it because it fits "
                    "would leave nothing to check the program against.",
                    "<b>Left out:</b> the creek's everyday flow, water that soaks into a dry streambed, and storage in ponds.",
                ],
            ),
            (
                13,
                "Validate",
                "planned",
                "Check the arithmetic against HEC-HMS, and the method against the USGS and the gauges.",
                [
                    "<b>HEC-HMS:</b> the same inputs should give the same flood within about 2%. The program is free but "
                    "has to be installed.",
                    "<b>Regression and gauges:</b> the table below shows how far these two already disagree with each other. "
                    "Decide before running what counts as a plausible range, so the result can't choose it.",
                    "<b>Finding:</b> Rock Creek straddles two USGS regions. For the 100-year flood the mountain equation gives "
                    "168 cfs and the foothills one 1,470. The gauge record says 1,430.",
                    "<b>Watch for:</b> Big Arroyo has years with no flow at all, which a Bulletin 17C analysis has to treat "
                    "separately, and a record whose two halves don't match.",
                ],
            ),
        ],
        "checkpoint": (
            "Checkpoint 4",
            [
                "HEC-HMS match within about 2%",
                "Peaks in a plausible range of StreamStats and the gauges",
                "Validation table written",
            ],
            "Where it stands: not started. The reference values are saved.",
        ),
    },
    {
        "title": "Stage 5 · Report and publish (weeks 5–6)",
        "steps": [
            (
                14,
                "Report generator",
                "planned",
                "Put every table, map and assumption into a formatted document, with nothing pasted by hand.",
                [
                    "<b>Recommended: Word (python-docx).</b> It installs with the other packages, and an engineer can edit "
                    "the result. Quarto is a separate program that every user would have to install.",
                    f"<b>Contents:</b> the list in {code('docs/scope.md')}.",
                    "<b>Watch for:</b> text that is written once and reads wrong for the next basin. Every sentence with a "
                    "number or a judgment has to come from the results.",
                ],
            ),
            (
                15,
                "Make it easy to run",
                "planned",
                f"One command, {code('hydroreport run --lat --lon')}, or a small web page.",
                [
                    "<b>Include:</b> an example report for each test basin, and a tagged version 1.0.",
                    "<b>Watch for:</b> four public services have to answer. When one is down, say which, and keep what was "
                    "already downloaded.",
                ],
            ),
            (
                16,
                "Share it",
                "planned",
                "Finish the README, write the LinkedIn post and add the resume line.",
                [
                    "<b>README:</b> a picture of a report page, the validation table and a quick start.",
                    "<b>Say clearly</b> that it is an academic tool, not for design.",
                    "<b>Resume line:</b> quote “within 2% of HEC-HMS” only if step 13 shows it.",
                ],
            ),
        ],
        "checkpoint": (
            "Checkpoint 5",
            [
                "A stranger can make a report from the README alone",
                "Report reads like a consultant's study",
                "v1.0 and post are live",
            ],
            "Where it stands: not started.",
        ),
    },
]

NEXT_ACTIONS = [
    "<b>Read the method notes,</b> and handbook chapters 9 and 10 (step 1).",
    "<b>Start step 13:</b> check the floods against HEC-HMS, the USGS and the gauges. First write down what will count as "
    "plausible.",
]


def basin_table() -> list:
    rows = [
        ["", "Big Arroyo near Thatcher", "Rock Creek above Fort Carson", "Lena Gulch at Lakewood"],
        ["Land", "Plains: grass and shrub", "Foothills: 93% evergreen forest", "Foothills and suburbs: 26% paved"],
        ["Gauge", "07120620", "07105945", "06719560"],
        ["Area: USGS, StreamStats", "15.4, 15.5 sq mi", "6.8, 6.8 sq mi", "9.1, 8.8 sq mi"],
        ["Yearly peaks", "37 (1983–2019)", "43 (1979–2025)", "45 (1973–2025)"],
        ["Median and largest peak", "54 and 1,780 cfs", "32 and 805 cfs", "227 and 868 cfs"],
        ["24-hour rain: 2-, 100-year", "1.87, 4.56 in", "2.02, 5.46 in", "1.93, 4.71 in"],
    ]
    return [
        KeepTogether([table(rows, [1.45 * inch, 1.65 * inch, 1.75 * inch, 1.65 * inch])]),
        Spacer(1, 6),
        KeepTogether(
            [
                Image(str(FIG_BASINS), width=6.2 * inch, height=6.2 * inch * _aspect(FIG_BASINS)),
                P(
                    "The basins from StreamStats, at one scale, with a dot at each outlet, and the largest flow of each "
                    "year at the gauge. The flow scales differ. Land cover is from NLCD 2021.",
                    "small",
                ),
            ]
        ),
        Spacer(1, 10),
    ]


def terrain_table() -> list:
    """What scripts/terrain.py measured inside each StreamStats outline."""
    t = pd.read_csv(SAVED / "terrain.csv").set_index("slug")
    lines = {
        "Ground at the outlet, gauge": lambda r: f"{r.outlet_ft:,}, {r.gauge_ft:,} ft",
        "Lowest and highest ground": lambda r: f"{r.lowest_ft:,} and {r.highest_ft:,} ft",
        "Average slope, published": lambda r: (
            f"{r.slope_pct:.1f}%, " + ("none" if pd.isna(r.published_slope_pct) else f"{r.published_slope_pct:.1f}%")
        ),
        "False pits, before and after": lambda r: f"{r.pits_before:,} and {r.pits_after:,}",
        "Cells changed": lambda r: f"{r.changed_pct:.2f}%",
        "Deepest cut": lambda r: f"{r.deepest_cut_ft:.0f} ft",
    }
    names = {"big_arroyo": "Big Arroyo", "rock_creek": "Rock Creek", "lena_gulch": "Lena Gulch"}
    rows = [["Inside the basin", *names.values()]]
    rows += [[label, *(text(t.loc[slug]) for slug in names)] for label, text in lines.items()]
    return [
        KeepTogether([table(rows, [2.0 * inch, 1.5 * inch, 1.5 * inch, 1.5 * inch])]),
        Spacer(1, 6),
        KeepTogether(
            [
                Image(str(FIG_TERRAIN), width=6.4 * inch, height=6.4 * inch * _aspect(FIG_TERRAIN)),
                P(
                    "The downloaded terrain with StreamStats' outlines over it, at one scale. Green is low and white is high, "
                    "over the range printed above each map. The outlines follow the ridges, which shows that the maps line up.",
                    "small",
                ),
            ]
        ),
        Spacer(1, 10),
    ]


def watershed_table() -> list:
    """What scripts/watersheds.py traced, against StreamStats."""
    t = pd.read_csv(SAVED / "watersheds.csv").set_index("slug")
    lines = {
        "Area traced": lambda r: f"{r.traced_sqmi:.2f} sq mi",
        "StreamStats, USGS gauge page": lambda r: f"{r.streamstats_sqmi:.2f}, {r.usgs_sqmi:.2f} sq mi",
        "Difference from StreamStats": lambda r: f"{r.difference_pct:+.1f}%".replace("-", "−"),
        "Only in the traced basin": lambda r: f"{r.only_traced_sqmi:.2f} sq mi",
        "Only in StreamStats' basin": lambda r: f"{r.only_streamstats_sqmi:.2f} sq mi",
        "Can reach the outlet": lambda r: f"{r.contributing_sqmi:.2f} sq mi",
        "Longest flow path": lambda r: f"{r.flow_path_miles:.1f} miles",
        "Outlet moved": lambda r: f"{r.outlet_moved_ft} ft",
    }
    names = {"big_arroyo": "Big Arroyo", "rock_creek": "Rock Creek", "lena_gulch": "Lena Gulch"}
    rows = [["", *names.values()]]
    rows += [[label, *(text(t.loc[slug]) for slug in names)] for label, text in lines.items()]
    return [
        KeepTogether([table(rows, [2.0 * inch, 1.5 * inch, 1.5 * inch, 1.5 * inch])]),
        Spacer(1, 6),
        KeepTogether(
            [
                Image(str(FIG_WATERSHEDS), width=6.4 * inch, height=6.4 * inch * _aspect(FIG_WATERSHEDS)),
                P(
                    "The traced watersheds and StreamStats' outlines, at one scale. They part company only on Lena Gulch's "
                    "suburban side and on Big Arroyo's flat divides. Streams are drawn where they drain 0.1 square miles or more.",
                    "small",
                ),
            ]
        ),
        Spacer(1, 10),
    ]


def shape_table() -> list:
    """What scripts/morphometrics.py measured."""
    t = pd.read_csv(SAVED / "morphometrics.csv").set_index("slug")
    lines = {
        "Area": lambda r: f"{r.area_sqmi:.2f} sq mi",
        "Perimeter": lambda r: f"{r.perimeter_mi:.1f} miles",
        "Compactness (a circle is 1)": lambda r: f"{r.compactness:.2f}",
        "Lowest to highest ground": lambda r: f"{r.lowest_ft:,.0f} to {r.highest_ft:,.0f} ft",
        "Relief": lambda r: f"{r.relief_ft:,.0f} ft",
        "Mean elevation": lambda r: f"{r.mean_ft:,.0f} ft",
        "Average ground slope": lambda r: f"{r.slope_pct:.1f}%",
        "Longest flow path": lambda r: f"{r.flow_path_mi:.1f} miles",
        "Its 10–85% slope": lambda r: f"{r.flow_path_slope_ft_per_mi:,.0f} ft per mile",
    }
    names = {"big_arroyo": "Big Arroyo", "rock_creek": "Rock Creek", "lena_gulch": "Lena Gulch"}
    rows = [["", *names.values()]]
    rows += [[label, *(text(t.loc[slug]) for slug in names)] for label, text in lines.items()]
    return [
        KeepTogether([table(rows, [2.0 * inch, 1.5 * inch, 1.5 * inch, 1.5 * inch])]),
        Spacer(1, 6),
        KeepTogether(
            [
                Image(str(FIG_HYPSOMETRIC), width=6.3 * inch, height=6.3 * inch * _aspect(FIG_HYPSOMETRIC)),
                P(
                    "Hypsometric curves: how much of each basin lies above each height. Each basin is stretched to its own "
                    "range, so only the shapes compare. A curve that sags means most of the land lies low.",
                    "small",
                ),
            ]
        ),
        Spacer(1, 10),
    ]


def cover_table() -> list:
    """Each basin's land cover, from scripts/landcover.py, and the TR-55 row that stands for it."""
    t = pd.read_csv(SAVED / "land_cover.csv")
    rows = [["Land cover", "Big Arroyo", "Rock Creek", "Lena Gulch", "TR-55 row"]]
    slugs = ("big_arroyo", "rock_creek", "lena_gulch")
    shares = t.pivot(index="nlcd", columns="slug", values="share_pct").fillna(0)
    for number, share in shares[shares.max(axis=1) >= 0.5].iterrows():
        here = t[t.nlcd == number].set_index("slug")
        names = list(dict.fromkeys(cover.LABELS[here.tr55_row[s]] for s in slugs if share[s] >= 0.05))
        cells = [f"{share[s]:.1f}%" if share[s] >= 0.05 else "—" for s in slugs]
        rows.append([cover.CLASSES[number].name, *cells, "; ".join(names)])
    return [
        KeepTogether([table(rows, [1.75 * inch, 0.85 * inch, 0.85 * inch, 0.85 * inch, 2.2 * inch])]),
        P(
            "Classes under 0.5% in every basin are left out. Where basins differ, rows are in the basins' order.",
            "small",
        ),
        KeepTogether(
            [
                Image(str(FIG_COVER_MAP), width=6.4 * inch, height=6.4 * inch * _aspect(FIG_COVER_MAP)),
                P("NLCD 2021 land cover, at one scale. The land outside each watershed is faded.", "small"),
            ]
        ),
        Spacer(1, 10),
    ]


def soil_table() -> list:
    """Each basin's soil groups, from scripts/soils.py."""
    t = pd.read_csv(SAVED / "soil_groups.csv").set_index(["slug", "group"])
    rows = [["Soil group", "Big Arroyo", "Rock Creek", "Lena Gulch"]]
    words = {"A": "A, takes water in fast", "B": "B", "C": "C", "D": "D, slow"}
    for group, label in words.items():
        cells = [t.loc[(slug, group)] for slug in ("big_arroyo", "rock_creek", "lena_gulch")]
        rows.append([label, *(f"{c.all_soils_pct:.1f}%  ({c.dominant_pct:.1f}%)" for c in cells)])
    return [
        KeepTogether(
            [
                table(rows, [1.8 * inch, 1.55 * inch, 1.55 * inch, 1.6 * inch]),
                Spacer(1, 3),
                P("Counting every soil in each map unit. In brackets, by the unit's dominant group alone.", "small"),
            ]
        ),
        KeepTogether(
            [
                Image(str(FIG_SOILS), width=6.4 * inch, height=6.4 * inch * _aspect(FIG_SOILS)),
                P(
                    "Soil groups, at one scale. Units that mix groups are drawn in a mix of their colors, so Rock Creek's gray-green "
                    "east is rock and shallow soil (D) with about a third of B.",
                    "small",
                ),
            ]
        ),
        Spacer(1, 10),
    ]


def curve_table() -> list:
    """Composite curve numbers and runoff under each assumption, from scripts/curve_numbers.py."""
    t = pd.read_csv(SAVED / "composite.csv").set_index(["slug", "case", "years"])
    slugs = ("big_arroyo", "rock_creek", "lena_gulch")
    cases = {
        "chosen": "<b>As chosen</b>",
        "fair": "Everything in fair condition",
        "good": "Everything in good condition",
        "dominant soils": "Main soil of each unit only",
        "dry": "Dry ground before the storm (AMC I)",
        "wet": "Wet ground before the storm (AMC III)",
    }
    rows = [["Curve number (100-year runoff, in)", "Big Arroyo", "Rock Creek", "Lena Gulch"]]
    for case, label in cases.items():
        cells = [t.loc[(s, case, 100)] if (s, case, 100) in t.index else None for s in slugs]
        rows.append([label, *("—" if c is None else f"{c.cn:.1f}  ({c.runoff_in:.2f})" for c in cells)])
    ways = {"runoff_in": "averaging the runoff", "runoff_from_average_cn_in": "averaging the curve numbers"}
    compare = [["Runoff (in), chosen settings", "Big Arroyo", "Rock Creek", "Lena Gulch"]]
    for years in (2, 10, 100):
        for column, label in ways.items():
            compare.append([f"{years}-year, {label}", *(f"{t.loc[(s, 'chosen', years), column]:.2f}" for s in slugs)])
    widths = [2.75 * inch, 1.25 * inch, 1.25 * inch, 1.25 * inch]
    return [
        KeepTogether(
            [
                table(rows, widths),
                Spacer(1, 3),
                P(
                    "Chosen: measured ground cover at Big Arroyo, good condition elsewhere, every soil counted, average ground (AMC II). Lawns are "
                    "always good. Runoff is from 24 hours of rain, averaging each part's.",
                    "small",
                ),
            ]
        ),
        Spacer(1, 8),
        KeepTogether([table(compare, widths), Spacer(1, 8)]),
        KeepTogether(
            [
                Image(str(FIG_CN_MAP), width=6.4 * inch, height=6.4 * inch * _aspect(FIG_CN_MAP)),
                P(
                    "Curve numbers, at one scale. The gap in Lena Gulch is the quarry, whose water stays in it.",
                    "small",
                ),
            ]
        ),
        Spacer(1, 10),
    ]


def rain_table() -> list:
    """Design depths and Atlas 14's own range, from scripts/storms.py."""
    t = pd.read_csv(SAVED / "design_rain.csv").round({"hours": 4}).set_index(["slug", "years", "hours"])
    rows = [["Rain (in)", "Big Arroyo", "Rock Creek", "Lena Gulch"]]
    for years in (2, 10, 100):
        for hours, label in ((1, "wettest hour"), (24, "whole day")):
            cells = [t.loc[(slug, years, hours)] for slug in ("big_arroyo", "rock_creek", "lena_gulch")]
            rows.append(
                [
                    f"{years}-year, {label}",
                    *(f"{c.design_in:.2f}  ({c.atlas14_in:.2f}: {c.lower_in:.2f}–{c.upper_in:.2f})" for c in cells),
                ]
            )
    return [
        KeepTogether(
            [
                table(rows, [1.6 * inch, 1.65 * inch, 1.65 * inch, 1.65 * inch]),
                Spacer(1, 3),
                P("Used in the storm. In brackets, Atlas 14 at a point and its 90% confidence range.", "small"),
            ]
        ),
        KeepTogether(
            [
                Image(str(FIG_RAIN), width=6.4 * inch, height=6.4 * inch * _aspect(FIG_RAIN)),
                P("The design storms. Most of the rain falls around noon, more of it at Big Arroyo.", "small"),
            ]
        ),
        Spacer(1, 10),
    ]


def travel_table() -> list:
    """Hours along the flow path, and by the other methods, from scripts/travel_time.py."""
    t = pd.read_csv(SAVED / "time_of_concentration.csv").set_index("slug")
    order = ["big_arroyo", "rock_creek", "lena_gulch"]
    rows = [["Hours", "Big Arroyo", "Rock Creek", "Lena Gulch"]]
    for column, label in (
        ("sheet_h", "Sheet flow, at most 100 feet"),
        ("shallow_h", "Shallow flow"),
        ("channel_h", "Channel"),
        ("hours", "<b>Time of concentration</b>"),
        ("lag_equation_h", "Lag equation instead"),
        ("channel_n_0.03_h", "With a smoother channel, n = 0.03"),
        ("channel_n_0.05_h", "With a rougher channel, n = 0.05"),
    ):
        mark = "<b>{:.2f}</b>" if column == "hours" else "{:.2f}"
        rows.append([label, *(mark.format(t.loc[slug, column]) for slug in order)])
    return [
        KeepTogether(
            [
                table(rows, [2.75 * inch, 1.25 * inch, 1.25 * inch, 1.25 * inch]),
                Spacer(1, 3),
                P(
                    "Rock Creek's channel takes its roughness from Jarrett's equation throughout, so n doesn't move it.",
                    "small",
                ),
            ]
        ),
        KeepTogether(
            [
                Image(str(FIG_TRAVEL), width=6.4 * inch, height=6.4 * inch * _aspect(FIG_TRAVEL)),
                P(
                    "The longest flow paths from the divide to the outlet. Water moves one dot further every half hour.",
                    "small",
                ),
            ]
        ),
        Spacer(1, 10),
    ]


def flood_table() -> list:
    """Peaks for every storm beside the gauges' estimates, from scripts/floods.py."""
    floods = pd.read_csv(SAVED / "floods.csv").set_index(["slug", "years"])
    choices = pd.read_csv(SAVED / "flood_choices.csv").set_index(["choice", "slug", "years"]).peak_cfs
    gauges = pd.read_csv(SAVED / "gauge_frequency.csv", dtype={"gauge": str}).set_index(["gauge", "years"]).cfs
    basins = (("big_arroyo", "07120620"), ("rock_creek", "07105945"), ("lena_gulch", None))

    def cfs(value: float) -> str:
        return f"{float(f'{value:.3g}'):,.0f}"

    rows = [["Peak (cfs)", "Big Arroyo", "dry", "gauge", "Rock Creek", "dry", "gauge", "Lena Gulch", "dry"]]
    for years in (2, 5, 10, 25, 50, 100):
        row = [f"{years}-year"]
        for slug, gauge in basins:
            row += [f"<b>{cfs(floods.peak_cfs[slug, years])}</b>", cfs(choices["dry ground", slug, years])]
            row += [cfs(gauges[gauge, years])] if gauge else []
        rows.append(row)
    volumes = [f"{floods.volume_acre_feet[slug, 100]:,.0f}" for slug, _ in basins]
    runoffs = [f"{floods.runoff_in[slug, 100]:.1f} of {floods.rain_in[slug, 100]:.1f} inches" for slug, _ in basins]
    return [
        KeepTogether(
            [
                table(rows, [w * inch for w in (0.85, 0.9, 0.6, 0.6, 0.95, 0.6, 0.6, 0.95, 0.6)]),
                Spacer(1, 3),
                P(
                    "Bold: the program's result. Dry: the same with dry ground before the storm. Gauge: the USGS's estimate "
                    "from the flood record; Lena Gulch's is worked out in step 13. In the 100-year storm, "
                    f"{runoffs[0]}, {runoffs[1]} and {runoffs[2]} of rain run off, or {volumes[0]}, {volumes[1]} and "
                    f"{volumes[2]} acre-feet.",
                    "small",
                ),
            ]
        ),
        KeepTogether(
            [
                Image(str(FIG_FLOODS), width=6.4 * inch, height=6.4 * inch * _aspect(FIG_FLOODS)),
                P("The design floods. The peak comes about two hours after the heaviest rain, at hour 12.", "small"),
            ]
        ),
        KeepTogether(
            [
                Image(str(FIG_CHOICES), width=6.4 * inch, height=6.4 * inch * _aspect(FIG_CHOICES)),
                P("How far each assumption moves the 100-year peak.", "small"),
            ]
        ),
        Spacer(1, 10),
    ]


def storm_shape(peaks: tuple[float, float]) -> list:
    return [
        KeepTogether(
            [
                Image(str(FIG_STORMS), width=6.3 * inch, height=6.3 * inch * _aspect(FIG_STORMS)),
                P(
                    f"The same 4.56 inches of rain, Big Arroyo's 100-year storm, on the demonstration basin of the cover. "
                    f"Type II puts 45% of it in the wettest hour; Atlas 14 says 61% for this place. The peak goes up by "
                    f"{100 * (peaks[1] / peaks[0] - 1):.0f}%. At Rock Creek the two agree for the 100-year storm, and at Lena "
                    "Gulch Type II is too sharp for the 2-year storm (45% against 39%), so the error goes both ways.",
                    "small",
                ),
            ]
        ),
        Spacer(1, 10),
    ]


def reference_table() -> list:
    """100-year and 2-year peaks by the regression equations and from the gauges."""
    regression = pd.read_csv(SAVED / "regression.csv", dtype={"gauge": str})
    regression["part"] = regression.cfs * regression.region_pct / 100
    blend = regression.groupby(["gauge", "years"]).part.sum()
    gauge = pd.read_csv(SAVED / "gauge_frequency.csv", dtype={"gauge": str}).set_index(["gauge", "years"]).cfs
    rows = [["Peak flow (cfs)", "2-year regression", "2-year gauge", "100-year regression", "100-year gauge"]]
    names = {"07120620": "Big Arroyo", "07105945": "Rock Creek", "06719560": "Lena Gulch"}
    for number, name in names.items():
        cells = [name]
        for years in (2, 100):
            cells.append(f"{float(f'{blend[number, years]:.3g}'):,.0f}")
            cells.append(f"{gauge[number, years]:,.0f}" if (number, years) in gauge.index else "Step 13")
        rows.append(cells)
    return [
        KeepTogether(
            [
                table(rows, [1.3 * inch, 1.3 * inch, 1.2 * inch, 1.45 * inch, 1.25 * inch]),
                Spacer(1, 4),
                P(
                    "Regression: the USGS equations StreamStats uses, weighted by region. Their standard error for the "
                    "100-year flood is 88% in the foothills region and 36% in the mountains, and they describe natural "
                    "land, so they are only a rough guide for Lena Gulch. Gauge: USGS analysis published in SIR 2016-5099, "
                    "which left Lena Gulch out.",
                    "small",
                ),
            ]
        ),
        Spacer(1, 10),
    ]


# --- the guide ---------------------------------------------------------------


def story(cover_peaks: dict[int, float], storm_peaks: tuple[float, float]) -> list:
    all_steps = [st for stage in STAGES for st in stage["steps"]]
    done = sum(1 for st in all_steps if st[2] == "done")
    in_progress = sum(1 for st in all_steps if st[2] == "progress")
    today = date.today()
    s: list = []

    # Cover
    s += [
        Spacer(1, 0.4 * inch),
        P("Auto Watershed Hydrology Report", "title"),
        P("A guide to what the project does, why, and how it is built", "subtitle"),
        P(
            f"Status: in progress · {done} of {len(all_steps)} steps done, {in_progress} in progress · "
            f"{today:%B} {today.day}, {today.year}",
            "subtitle",
        ),
        P(f"Code: <link href='{REPO}' color='#257de0'>{REPO.removeprefix('https://')}</link>", "subtitle"),
        P(
            f"Plan: <link href='{BOARD}' color='#257de0'>N1 Automated watershed hydrology report steps</link> (whiteboard)",
            "subtitle",
        ),
        Spacer(1, 0.25 * inch),
        Image(str(FIG_COVER), width=6.4 * inch, height=6.4 * inch * _aspect(FIG_COVER)),
        P(
            f"What the program will work out for any basin, shown on a made-up one: {DEMO_AREA:g} square miles, curve number "
            f"{DEMO_CN}, time of concentration {DEMO_TC:g} hours. The rainfall is real, from NOAA Atlas 14 at Big Arroyo in "
            f"southeastern Colorado. The 100-year peak is {cover_peaks[100] / cover_peaks[2]:.0f} times the 2-year one, from "
            "only 2.4 times the rain. This is a demonstration, not a result.",
            "small",
        ),
        PageBreak(),
    ]

    s += contents()

    # Where it stands
    s += [
        P("Where the project stands", "h1"),
        callout(
            "<b>Started on December 31, 2026.</b> Stage 1 is complete apart from some reading. The scope is set, and three test basins are "
            "chosen with their USGS outlines, flood records and rainfall saved. The method notes are drafted. The terrain "
            "of all three basins is ready and their watersheds are traced. Two match StreamStats within 2%. Lena Gulch is "
            "6.3% smaller, mostly in its suburbs. Their shape and steepness are measured, which completes stage 2. "
            "Their land cover and soils are combined into curve numbers of 76, 71 and 82, which completes stage 3. Their design storms are built, and water takes 3.8, 3.0 and 2.8 hours to cross them. Their floods are worked out, and come out about twice the gauges' estimates for the 100-year storm. Step 13 looks into why."
        ),
        Spacer(1, 6),
        P("What to do next", "h2"),
        bullets(NEXT_ACTIONS),
        P("Decisions made", "h2"),
        bullets(
            [
                "<b>The three test basins are agreed:</b> Big Arroyo, Rock Creek and Lena Gulch (step 2).",
                "<b>Storms are built from each site's Atlas 14 rainfall,</b> not the Type II pattern the plan named, which the "
                "NRCS handbook says to stop using here. Type II stays as an option (step 10).",
                "<b>Floods are worked out minute by minute,</b> since the handbook's longer steps lower the peaks (step 12).",
                "<b>Travel times follow the flow path,</b> not the lag equation, and the mountain roughness equation stops at "
                "the 4% slope it was measured to (step 11).",
                "<b>Rain is reduced for the size of the basin,</b> as Atlas 14's manual describes (step 10).",
                "<b>Big Arroyo uses its measured ground cover,</b> 75.5% on the grassland. Fair condition, the first choice, is "
                "shown as the cautious case. The other basins use good (step 9).",
                "<b>Each part's runoff is worked out, then averaged,</b> instead of averaging curve numbers first (step 9).",
                "<b>Every soil in a map unit counts,</b> by its share, not only the main one (step 8).",
                "<b>Lena Gulch's area is accepted at 6.3% below StreamStats,</b> as a stated limit of terrain in towns (step 5).",
                "<b>The quarry's 227 acres stay out of Lena Gulch's flood,</b> since their water can't reach the gauge (step 5).",
                "<b>The outlet snaps to the nearest stream,</b> not the largest one in reach (step 5).",
                "<b>WhiteboxTools does the terrain work,</b> not pysheds, which takes over a minute to load on this "
                "computer's Python.",
                "<b>Reference data is kept in Git.</b> The USGS and NOAA revise their figures and their services fail at times, "
                "so the values this project is judged against are saved with it.",
                "<b>The gauges' flood estimates come from a USGS report</b> (SIR 2016-5099) for Big Arroyo and Rock Creek. "
                "Step 13 repeats them with the years recorded since.",
            ]
        ),
        PageBreak(),
    ]

    # 1. Objective
    s += [
        P("1. What this project is for", "h1"),
        P(
            "Before anyone builds a bridge, a culvert or a pond, someone has to answer one question: <b>how much water could "
            "come down this stream?</b> The answer is a hydrology study. An engineer outlines the land that drains to the "
            "site, describes its ground, looks up the design rainfall and works out the flood."
        ),
        P(
            "Most of that work is the same every time: download maps, clip them, look up tables, copy numbers into a "
            "report. This project does it from a single point on a map:"
        ),
        bullets(
            [
                "It downloads the terrain and <b>outlines the watershed</b> above the point.",
                "It measures the basin's shape, slope and longest flow path.",
                "It works out a <b>curve number</b> from land cover and soils.",
                "It looks up the design rainfall and computes the <b>flood hydrograph</b> for each storm, 2- to 100-year.",
                "It writes all of it up as a <b>formatted report</b>, with maps, tables and assumptions.",
            ]
        ),
        P("Who it is for", "h2"),
        P(
            "It is a portfolio project aimed at water resources roles. Downloading data and running equations is the easy "
            "part. What it should show is judgment: knowing where each method stops working, checking the answer against "
            "independent ones, and saying plainly how far to trust it."
        ),
        P("What finished looks like", "h2"),
        callout(
            "One command turns an outlet point into a report. It is validated on the three test basins. Version 1.0, the README "
            "and the post are public. The plan allows about 4–6 weeks at 15 hours a week, in five stages, each ending in a "
            "checkpoint that must be true before moving on."
        ),
        PageBreak(),
    ]

    # 2. Key terms
    terms = [
        ["Term", "Meaning"],
        ["Watershed, basin, catchment", "All the land that drains to one point. The three words mean the same here."],
        ["Outlet, pour point", "The point on the stream where the flood is wanted."],
        ["DEM", "Digital elevation model: a grid of ground heights. This project's cells are about 10 m wide."],
        ["3DEP", "The USGS program that maps the country's elevation and publishes the DEM."],
        [
            "Breach, fill",
            "Two ways to remove false pits from a DEM so water can flow out: cut a channel through the barrier, or raise the "
            "pit to its rim.",
        ],
        ["D8", "The rule that each cell drains to the steepest of its eight neighbors."],
        [
            "Flow accumulation",
            "How many cells drain through each cell. Streams are where it is large.",
        ],
        ["Snapping", "Moving the outlet onto the nearest stream cell, since a map click rarely lands on it."],
        ["Longest flow path", "The route of the drop of water that travels farthest to reach the outlet."],
        [
            "10–85% slope",
            "The stream's slope between 10% and 85% of the flow path's length, leaving out the flat end and the steep start.",
        ],
        ["Hypsometric curve", "How much of the basin lies above each elevation."],
        ["Compactness", "The basin's perimeter against that of a circle of the same area. Rounder basins peak faster."],
        ["NLCD", "National Land Cover Database: what covers each 30 m of the country."],
        ["SSURGO, STATSGO", "The USDA's detailed soil survey, and its simplified version."],
        [
            "Hydrologic soil group",
            "A to D, by how fast wet soil absorbs water: A is sand, D is clay or shallow rock.",
        ],
        [
            "Curve number (CN)",
            "One number from 0 to 100 for how much rain runs off. Pavement is 98. It depends on cover and soil group.",
        ],
        [
            "Hydrologic condition",
            "Poor, fair or good: how well plants cover the ground. Better cover means a lower CN.",
        ],
        ["Initial abstraction (Ia)", "Rain lost before any runs off: wetting leaves, filling puddles, soaking in."],
        ["Antecedent moisture (AMC)", "How wet the ground already is: I dry, II average, III wet."],
        [
            "Return period",
            "The 100-year flood has a 1% chance of being equalled or exceeded in any year; the 2-year flood, 50%.",
        ],
        ["NOAA Atlas 14", "The national tables of how much rain falls for each duration and return period."],
        ["Type II storm", "A standard pattern, from the 1970s, for how a day's rain is spread over the day."],
        [
            "Time of concentration (Tc)",
            "How long water takes from the farthest point to the outlet. Shorter means a higher peak.",
        ],
        ["Lag", "The delay between the middle of the rain burst and the peak flow, taken as 0.6 Tc."],
        [
            "Hydrograph",
            "Flow against time at one point. Its highest value is the peak and the area under it is the volume.",
        ],
        [
            "Unit hydrograph",
            "The hydrograph one inch of runoff makes. Any storm is a sum of scaled, delayed copies of it.",
        ],
        ["Peak rate factor", "The 484 in the unit hydrograph's peak. Higher in steep land, lower in flat land."],
        ["cfs", "Cubic feet per second, the unit of flow used here."],
        ["StreamStats", "A USGS website that outlines basins and estimates their floods from regional equations."],
        [
            "Regression equation",
            "A formula fitted to many gauged streams, which estimates floods where there is no gauge.",
        ],
        ["Bulletin 17C", "The federal method for estimating rare floods from a gauge's yearly peaks."],
        ["HEC-HMS", "The Army Corps of Engineers' hydrology program, used here as an independent check."],
        ["CI (GitHub Actions)", "Continuous integration: GitHub runs the tests every time code is pushed."],
    ]
    s += [P("2. Terms used in this guide", "h1"), table(terms, [1.75 * inch, 4.75 * inch]), Spacer(1, 12)]

    # 3. How it works
    s += [
        PageBreak(),
        P("3. How the project works", "h1"),
        P("The project is a pipeline: each part feeds the next. Boxes turn blue once they work on the test basins."),
        Spacer(1, 4),
        pipeline_diagram(),
        Spacer(1, 10),
        table(
            [
                ["Part", "What happens", "Data", "Code", "Steps"],
                [
                    "Terrain",
                    "Download the DEM around the outlet, project it, remove false pits.",
                    "USGS 3DEP",
                    "dem.py *",
                    "4",
                ],
                [
                    "Watershed",
                    "Snap the outlet, trace the basin, streams and longest flow path, and measure them.",
                    "—",
                    "delineate.py *<br/>morph.py *",
                    "5–6",
                ],
                [
                    "Ground",
                    "Combine land cover and soils into a curve number for each cell, and average them.",
                    "NLCD 2021<br/>SSURGO",
                    "cover.py *<br/>soils.py *<br/>cn.py *",
                    "7–9",
                ],
                ["Storm", "Look up 24-hour depths and spread them over the day.", "NOAA Atlas 14", "rain.py *", "10"],
                [
                    "Flood",
                    "Travel time, runoff and the hydrograph for each storm.",
                    "—",
                    "tc.py *<br/>hydro.py *",
                    "11–12",
                ],
                ["Checks", "Compare with StreamStats, the gauges and HEC-HMS.", "USGS", "usgs.py *", "13"],
                ["Report", "Write the document, with every table and figure.", "—", "report.py", "14"],
            ],
            [0.85 * inch, 2.75 * inch, 1.1 * inch, 1.15 * inch, 0.65 * inch],
        ),
        P("* Started. The other files are planned names, in src/hydroreport/.", "small"),
        Spacer(1, 6),
        KeepTogether(
            [
                P("From rain to runoff", "h2"),
                P(
                    "Some rain never reaches the stream. The curve number says how much does. With S the most the ground can "
                    "hold back and P the rain, both in inches, the runoff Q is:"
                ),
                P("S = 1000 / CN − 10", "eq"),
                P("Q = (P − 0.2 S)² / (P + 0.8 S),  once P is above 0.2 S; before that, none", "eq"),
                Image(str(FIG_CN), width=6.3 * inch, height=6.3 * inch * _aspect(FIG_CN)),
                P(
                    "Runoff from one storm for five curve numbers. A small change in CN matters most in small storms: from 3 "
                    f"inches of rain, CN 62 gives {float(hydro.runoff(3, 62)):.2f} in of runoff and CN 74 gives "
                    f"{float(hydro.runoff(3, 74)):.2f}.",
                    "small",
                ),
            ]
        ),
        KeepTogether(
            [
                P("From runoff to a flood", "h2"),
                P(
                    "Runoff from near the outlet arrives first and from the far end last. The <b>time of concentration</b> "
                    "measures that spread. It is the travel time along the longest flow path, in three parts: a thin sheet "
                    "over the ground (100 ft at most), then shallow rills, then the channel."
                ),
                P(
                    "The <b>unit hydrograph</b> is the flood that one inch of runoff makes. Its shape is standard, and the "
                    "basin sets its scale:"
                ),
                P("T<sub>p</sub> = D / 2 + 0.6 T<sub>c</sub>", "eq"),
                P("q<sub>p</sub> = 484 A / T<sub>p</sub>", "eq"),
                P(
                    "T<sub>p</sub> is the time to peak (hours), D the time step, about 0.133 T<sub>c</sub>, A the area (square "
                    "miles) and q<sub>p</sub> the peak (cfs per inch). Each step's runoff makes its own small flood, a step "
                    "later than the last. Added together they are the storm's hydrograph, as on the cover."
                ),
            ]
        ),
        KeepTogether(
            [
                P("How the answer is checked", "h2"),
                P("Three independent checks, because each one can miss what another catches:"),
                table(
                    [
                        ["Check", "What it tests", "Target"],
                        ["StreamStats' outline", "Whether the right land was traced", "Area within 5%"],
                        ["HEC-HMS, same inputs", "Whether the equations are coded correctly", "Peak within about 2%"],
                        [
                            "USGS regression and gauge records",
                            "Whether the method suits the basin",
                            "A plausible range, set before running",
                        ],
                    ],
                    [2.3 * inch, 2.5 * inch, 1.7 * inch],
                ),
                Spacer(1, 6),
                P(
                    "Matching HEC-HMS shows the arithmetic is right. It doesn't show the flood is, because both programs would "
                    "share the same wrong curve number. Only the gauges can speak to that."
                ),
            ]
        ),
        Spacer(1, 14),
    ]

    # 4. Steps
    s += [
        P("4. The plan, step by step", "h1"),
        P(
            f"The project follows a {len(all_steps)}-step plan in five stages, worked in order. Each stage ends "
            "with a gray checkpoint: a list of things that must be true before the next stage starts. Planned steps "
            "say what they will involve and what to watch for. As each step is worked on, this guide will record "
            "the decisions made and what turned up."
        ),
    ]
    extras = {
        2: basin_table,
        4: terrain_table,
        5: watershed_table,
        6: shape_table,
        7: cover_table,
        8: soil_table,
        9: curve_table,
        10: lambda: rain_table() + storm_shape(storm_peaks),
        11: travel_table,
        12: flood_table,
        13: reference_table,
    }
    for stage in STAGES:
        for i, (number, title, status, what, details) in enumerate(stage["steps"]):
            block = step(number, title, status, what, details)
            if i == 0:  # keep the stage heading on the same page as its first step
                block[0] = KeepTogether([P(stage["title"], "stage"), *block[0]._content])  # nested ones break early
            s += block
            if number in extras:
                s += extras[number]()
        s += checkpoint(*stage["checkpoint"])

    # 5. Running it
    s += [
        KeepTogether(
            [
                P("5. Running it yourself", "h1"),
                P(
                    "So far the tests, the reference data, the terrain, the watersheds, their measures, land cover, soils, curve numbers, design storms, travel times and floods, and this guide can be run. Python 3.13 or newer; 3.15 was tested."
                ),
                listing(
                    """
py -m venv .venv                  # macOS/Linux: python3 -m venv .venv
.venv\\Scripts\\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .        # the hydroreport package itself
pytest                            # run the tests
python scripts/test_basins.py     # fetch the reference data, under a minute
python scripts/terrain.py         # download and check the terrain
python scripts/watersheds.py      # trace the watersheds, under a minute
python scripts/morphometrics.py   # measure them, under a minute
python scripts/landcover.py       # map their land cover, under a minute
python scripts/soils.py           # map their soils, under a minute
python scripts/curve_numbers.py   # work out their curve numbers, under a minute
python scripts/storms.py          # build their design storms, under a minute
python scripts/travel_time.py     # time the water, under a minute
python scripts/flood_timing.py    # time real floods, 10 minutes at first
python scripts/floods.py          # work out the design floods, under a minute
python docs/build_guide.py        # rebuild this guide
"""
                ),
                P("The rainfall and flood equations already work from Python. This is the cover's 100-year storm:"),
                listing(
                    """
import numpy as np
from hydroreport import hydro, rain

table = rain.atlas14(37.5214, -104.0592)            # NOAA depths, inches
depths = table[:, rain.RETURN_PERIODS.index(100)]   # 5 minutes to 24 hours
step = hydro.STEP                                   # a minute, in hours
t = np.arange(0, 24 + step / 2, step)
fallen = depths[-1] * rain.centred(t, rain.smooth(depths))
flow = hydro.hydrograph(fallen, area=5, cn=74, tc=1.5, step=step)
print(round(flow.max()), "cfs")
"""
                ),
            ]
        ),
        KeepTogether(
            [
                P("Project layout", "h2"),
                table(
                    [
                        ["Path", "Contents", "Status"],
                        ["docs/", "This guide, build_guide.py, method.md, scope.md and the figures", "Started"],
                        [
                            "src/hydroreport/",
                            "The program: settings, terrain, watersheds, shape, land cover, soils, curve numbers, rainfall, hydrographs, USGS data",
                            "Started",
                        ],
                        ["studies/", "One YAML file per study: outlet, projection, storms, options", "Started"],
                        ["scripts/test_basins.py", "Downloads the reference data and draws the basins", "Done"],
                        ["scripts/terrain.py", "Downloads the terrain, checks it and draws it", "Done"],
                        ["scripts/watersheds.py", "Traces the watersheds and compares them with StreamStats", "Done"],
                        ["scripts/morphometrics.py", "Measures the watersheds and draws their curves", "Done"],
                        ["scripts/landcover.py", "Maps the land cover and matches it to TR-55", "Done"],
                        ["scripts/soils.py", "Maps the hydrologic soil groups", "Done"],
                        ["scripts/curve_numbers.py", "Combines cover and soil into curve numbers", "Done"],
                        ["scripts/storms.py", "Builds the design storms", "Done"],
                        ["scripts/travel_time.py", "Works out the times of concentration", "Done"],
                        ["scripts/flood_timing.py", "Measures how fast real floods passed two gauges", "Done"],
                        ["scripts/floods.py", "Works out the design floods and what moves them most", "Done"],
                        [
                            "data/test_basins/",
                            "Outlines, peaks, rainfall, USGS floods and the results so far",
                            "Started",
                        ],
                        ["data/cache/", "Terrain, land cover, soil and flow downloads, kept out of Git", "Started"],
                        ["tests/", "Automated tests (pytest)", "Started"],
                        ["requirements.txt", "The Python packages, at exact versions", "Done"],
                        ["examples/", "A finished report for each test basin", "Planned"],
                    ],
                    [1.7 * inch, 3.9 * inch, 0.9 * inch],
                ),
            ]
        ),
        Spacer(1, 18),
    ]

    # 6. Limits
    s += [
        KeepTogether(
            [
                P("6. Known limitations", "h1"),
                P("These come with the plan. The README and every report should repeat them."),
                bullets(
                    [
                        "<b>Not for design.</b> It is an academic tool. Real designs need a site visit, a review and a "
                        "licensed engineer.",
                        "<b>Small basins only.</b> Up to 20 square miles, treated as one unit, with no reservoirs or channel "
                        "routing.",
                        "<b>Rain only.</b> No snowmelt, and no allowance for burned land.",
                        "<b>The curve number is a rough tool.</b> It was made for small farm basins and is least reliable in "
                        "small storms, where most of the rain soaks in.",
                        "<b>Towns bend the rules.</b> Storm drains move water across the boundaries that terrain shows, and "
                        "ponds hold it back. Neither is in the data.",
                        "<b>Channels are assumed.</b> Their size and roughness can't be read from a 10 m DEM, and the time of "
                        "concentration depends on them.",
                        "<b>The checks are loose too.</b> The USGS equations' own standard error is 36% to 88% for the 100-year "
                        "flood, and 40 years of record says little about a 100-year one.",
                    ]
                ),
            ]
        ),
        Spacer(1, 6),
        KeepTogether(
            [
                P("7. References", "h1"),
                bullets(
                    [
                        "NRCS (1986). <i>Urban Hydrology for Small Watersheds</i>, Technical Release 55, 2nd ed. "
                        "<link href='https://www.nrc.gov/docs/ML1421/ML14219A437.pdf' color='#257de0'>PDF</link>.",
                        "NRCS. <i>National Engineering Handbook</i>, Part 630, Hydrology. Chapter 4, Storm Rainfall Depth and "
                        "Distribution (2019), "
                        "<link href='https://directives.nrcs.usda.gov/sites/default/files2/1712930592/29495.pdf' "
                        "color='#257de0'>PDF</link>; chapter 15, Time of Concentration (2010), "
                        "<link href='https://damtoolbox.org/images/2/20/NEH15.pdf' color='#257de0'>PDF</link>; chapter 16, "
                        "Hydrographs (2007), "
                        "<link href='https://directives.nrcs.usda.gov/sites/default/files2/1720461096/Chapter%2016%20-%20Hydrographs.pdf' "
                        "color='#257de0'>PDF</link>; chapter 9, Hydrologic Soil-Cover Complexes (2004), "
                        "<link href='https://www.damtoolbox.org/images/0/04/NEH9.pdf' color='#257de0'>PDF</link>; chapter 10, "
                        "Estimation of Direct Runoff from Storm Rainfall (2004), "
                        "<link href='https://mail.irrigationtoolbox.com/NEH/Part630_Hydrology/H_210_630_10.pdf' "
                        "color='#257de0'>PDF</link>.",
                        "NOAA (2013). <i>Atlas 14: Precipitation-Frequency Atlas of the United States</i>, Volume 8, Version 2. "
                        "<link href='https://hdsc.nws.noaa.gov/pfds/' color='#257de0'>Data server</link>; "
                        "<link href='https://www.weather.gov/media/owp/oh/hdsc/docs/Atlas14_Volume8.pdf' color='#257de0'>manual</link>.",
                        "U.S. Weather Bureau (1957–1960). <i>Rainfall Intensity-Frequency Regime</i>, Technical Paper 29: the curves for "
                        "area, used through Leclerc and Schaake's equation (1972) as given by Allen and DeGaetano, "
                        "<link href='https://ams.confex.com/ams/pdfpapers/41142.pdf' color='#257de0'>PDF</link>.",
                        "Jarrett, R.D. (1985). <i>Determination of Roughness Coefficients for Streams in Colorado</i>, USGS WRIR 85-4004. "
                        "<link href='https://pubs.usgs.gov/wri/1985/4004/report.pdf' color='#257de0'>PDF</link>.",
                        "Bieger, K. and others (2015). “Development and Evaluation of Bankfull Hydraulic Geometry Relationships for the "
                        "Physiographic Regions of the United States”, <i>JAWRA</i> 51. "
                        "<link href='https://doi.org/10.1111/jawr.12282' color='#257de0'>doi:10.1111/jawr.12282</link>.",
                        "USGS (2016). <i>Paleoflood Investigations to Improve Peak-Streamflow Regional-Regression Equations for "
                        "Natural Streamflow in Eastern Colorado, 2015</i>, SIR 2016-5099. "
                        "<link href='https://pubs.usgs.gov/sir/2016/5099/sir20165099.pdf' color='#257de0'>PDF</link>. Source of "
                        "the foothills equations and the gauges' flood estimates.",
                        "USGS (2009). <i>Regional Regression Equations for Estimation of Natural Streamflow Statistics in "
                        "Colorado</i>, SIR 2009-5136. "
                        "<link href='https://pubs.usgs.gov/sir/2009/5136/pdf/SIR09-5136.pdf' color='#257de0'>PDF</link>.",
                        "USGS. <i>StreamStats</i>. <link href='https://streamstats.usgs.gov/' color='#257de0'>Website</link>; "
                        "outlines retrieved December 31, 2026.",
                        "USGS. <i>3D Elevation Program</i>, 1/3 arc-second DEM, tiles n38w104, n38w105, n39w105 and n40w106; "
                        "retrieved December 31, 2026.",
                        "USGS and partners. <i>National Land Cover Database 2021</i>, land cover and impervious surface; "
                        "<link href='https://www.mrlc.gov/' color='#257de0'>MRLC</link>, retrieved January 1, 2027.",
                        "USDA NRCS. <i>Soil Survey Geographic Database (SSURGO)</i>, surveys CO625, CO628, CO640 and CO641, versions of "
                        "September 1, 2026; <link href='https://sdmdataaccess.sc.egov.usda.gov/' color='#257de0'>Soil Data "
                        "Access</link>, retrieved January 1, 2027.",
                        "LANDFIRE 2023 Existing Vegetation Type. <link href='https://landfire.gov/' color='#257de0'>Website</link>. "
                        "Used to decide what each basin's shrubland is.",
                        "University of Montana and USDA. <i>Rangeland Analysis Platform</i>, vegetation cover version 3, 1986–2024. "
                        "<link href='https://rangelands.app/' color='#257de0'>Website</link>. The error quoted for bare ground is from "
                        "<link href='https://pubs.usgs.gov/publication/70263798' color='#257de0'>Harrison and others (2025)</link>.",
                        "USGS. National Water Information System, peak streamflow for Colorado, retrieved December 31, 2026, and flow readings at two gauges, retrieved January 1, 2027.",
                    ]
                ),
            ]
        ),
    ]
    return s


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cover_peaks = draw_cover_figure()
    draw_curve_number_figure()
    storm_peaks = draw_storm_figure()
    print("Demo peaks (cfs):", {t: round(q) for t, q in cover_peaks.items()}, "storm shapes:", *map(round, storm_peaks))
    doc = SimpleDocTemplate(
        str(OUT),
        pagesize=letter,
        leftMargin=inch,
        rightMargin=inch,
        topMargin=0.9 * inch,
        bottomMargin=0.9 * inch,
        title="Auto Watershed Hydrology Report: project guide",
        author="Auto Watershed Hydrology Report project",
        subject="How the project works and how it is built",
    )
    doc.multiBuild(story(cover_peaks, storm_peaks), onFirstPage=_footer, onLaterPages=_footer)
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
