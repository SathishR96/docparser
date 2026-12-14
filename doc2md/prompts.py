"""Prompts. Each starts with a `TASK:` line (the mock backend routes on it).

They follow how a careful person reads a document: look at the layout first,
then read one region at a time, list the boxes before tracing the arrows,
and finally compare the result with the original and fix what differs.
"""

SYSTEM = ("You are a meticulous document analyst converting documents to Markdown. "
          "You transcribe text exactly as written (never summarise, translate or correct it), "
          "you never invent content that is not visible, and you answer in the JSON format asked for, "
          "with no commentary.")

SHAPE_GUIDE = """Allowed shape values (pick the one that matches the drawn outline):
- process: plain rectangle with square corners
- rounded: rectangle with rounded corners
- terminator: pill / stadium / oval used for Start or End
- decision: diamond
- io: parallelogram slanting right (data, input/output)
- io_alt: parallelogram slanting left
- subroutine: rectangle with double vertical lines at both sides (predefined process)
- database: cylinder
- circle: circle (connector, on-page reference)
- double_circle: two concentric circles
- hexagon: hexagon (preparation)
- document: rectangle with a wavy bottom edge
- multi_document: stacked wavy-bottom rectangles
- manual_input: rectangle with a sloped top edge
- manual_operation: trapezoid wider at the top
- trapezoid_alt: trapezoid wider at the bottom
- delay: D shape (flat left, rounded right)
- off_page: pentagon / home-plate pointing down (off-page connector)
- flag: flag / asymmetric shape / chevron step
- stored_data: shape with curved left and right sides
- cloud: cloud
- note: callout, comment bracket or sticky note
- text: words with no outline"""


def coord_rule(mode: str, w: int, h: int) -> str:
    if mode == "absolute":
        return (f"Bounding boxes are [x0, y0, x1, y1] in pixels of the image as you see it "
                f"({w} x {h}), origin top-left.")
    return "Bounding boxes are [x0, y0, x1, y1] normalised to 0-1000 on both axes, origin top-left."


def in_coord_order(prompt: str, mode: str) -> str:
    """Models trained on y-first boxes (Gemma) are asked for them that way
    everywhere, instead of hoping they switch order on request."""
    return prompt.replace("[x0, y0, x1, y1]", "[y0, x0, y1, x1]") if mode == "yx1000" else prompt


def probe_box(coord: str) -> str:
    return f"""TASK: PROBE_BOX
This picture has exactly one filled blue rectangle. Give its bounding box. {coord}
Return JSON: {{"bbox": [x0, y0, x1, y1]}}"""


def layout(coord: str, native_hint: str = "") -> str:
    return f"""TASK: LAYOUT
Look at this document page the way a reader skims it before reading: find every distinct region and
its role. {coord}

Region types: title, heading, paragraph, list, table, flowchart, block_diagram, table_flowchart
(a table whose cells and arrows describe a process), chart, image (photo/illustration/logo),
caption, formula, header_footer (running header, footer, page number).

Rules:
- One region per paragraph, list, table or diagram. A diagram's labels belong to the diagram, not
  to separate paragraphs. A table's cells belong to the table.
- reading_order follows how a person reads the page (columns top-to-bottom, left column first).
- level: heading level 1-4 for title/heading, else 0.
{native_hint}
Return JSON:
{{"regions": [{{"type": "...", "bbox": [x0, y0, x1, y1], "reading_order": 1, "level": 0}}]}}"""


CLASSIFY = """TASK: CLASSIFY
What is in this picture? Choose one kind:
flowchart, block_diagram, table, table_flowchart, chart, text (mostly prose), mixed (several of
these together), photo (photo, illustration, logo, screenshot with no diagram/table structure).
Return JSON: {"kind": "...", "reason": "<one short sentence>"}"""


def ocr(native_hint: str = "") -> str:
    return f"""TASK: OCR
Transcribe all text in this image exactly, as Markdown.
- Keep line breaks between paragraphs; join lines that are one sentence wrapped.
- Bullets -> "- ", numbered items -> "1. ", headings -> "#", "##", ... by visual size.
- Keep **bold** and *italic* where clearly visible. Keep the original language and spelling.
- Do not describe the image, do not add anything that is not written there.
{native_hint}
Return JSON: {{"markdown": "..."}}"""


def diagram_nodes(coord: str, native_hint: str = "", tile: bool = False) -> str:
    part = ("\nThis image is one tile of a larger diagram. List every shape you can see in it, including "
            "shapes cut off at the tile edge (give the visible part's bbox and the visible text).\n") if tile else ""
    return f"""TASK: DIAGRAM_NODES
This image is a flowchart or block diagram. First step only: list every shape (box) - not the
arrows yet.{part} Read it like a person: scan top-to-bottom, left-to-right, and look at each outline
carefully to choose its shape. {coord}

{SHAPE_GUIDE}

Also list containers (swimlanes, dashed group boxes, columns with a heading) as groups, and say
which group each node sits in. Choose direction: TD if the flow mainly goes down, LR if it goes right.
Label text must be copied exactly (keep line breaks as \\n).
{native_hint}
Return JSON:
{{"direction": "TD", "title": "", "groups": [{{"id": "g1", "label": "...", "parent": null}}],
  "nodes": [{{"id": "n1", "label": "...", "shape": "process", "bbox": [x0, y0, x1, y1], "group": null}}]}}"""


def diagram_edges(nodes_listing: str, marked: bool = False, mode: str = "trace") -> str:
    marks = ("The first image shows every shape outlined in colour with its id in a small tag at its "
             "top-left corner; the second image is the same diagram without marks. Use the ids from "
             "the tags.\n") if marked else ""
    how = ("Trace every line and arrow, one at a time, from where it starts to where its arrowhead points."
           if mode == "trace" else
           "Go through the shapes one by one in id order. For each shape, look at every line touching "
           "its outline and say where that line goes.")
    return f"""TASK: DIAGRAM_EDGES
{marks}These are the shapes already found in this diagram:
{nodes_listing}

Second step: {how} For each connection give:
- source, target: node ids from the list above (the arrowhead is at the target)
- label: text written on or next to the line (e.g. Yes / No), "" if none
- style: solid | dotted (dashed lines too) | thick
- arrow_start / arrow_end: true where an arrowhead is drawn
Lines that split or merge count once per pair of shapes they connect. Lines that cross other lines
or pass behind shapes keep going: follow them to their real end. Decisions usually have two or
more outgoing lines - check every corner of each diamond. Do not invent connections.
Return JSON: {{"edges": [{{"source": "n1", "target": "n2", "label": "", "style": "solid",
"arrow_start": false, "arrow_end": true}}]}}"""


def critic_diagram(description: str, lint_text: str, has_render: bool, hints: str = "",
                   marked: bool = False) -> str:
    imgs = "The first image is the original."
    if marked:
        imgs += " The second image is the original with each transcribed shape outlined and tagged with its id."
    if has_render:
        imgs += " The last image is our Mermaid rendering of the transcription."
    return f"""TASK: CRITIC_DIAGRAM
You are reviewing someone else's transcription of a diagram. {imgs}
Their transcription:
{description}

Automatic checks found:
{lint_text or "- nothing"}

Things to verify specifically (from independent checks; each may or may not be real):
{hints or "- nothing"}

Compare carefully with the original, shape by shape and arrow by arrow:
missing or extra nodes, wrong label text, wrong shape, missing or extra edges, reversed arrows,
missing edge labels (Yes/No), wrong grouping, wrong direction.
Only report differences you can actually see. If you need a closer look at a part, add its bbox
(same coordinates as the nodes) to "zoom".
Return JSON:
{{"verdict": "pass" | "fail", "score": 0-10,
  "issues": [{{"type": "missing_node|extra_node|wrong_label|wrong_shape|missing_edge|extra_edge|reversed_edge|edge_label|grouping|direction",
              "detail": "...", "bbox": null}}],
  "zoom": []}}"""


def refine_diagram(graph_json: str, issues_text: str, n_zoom: int) -> str:
    zoom = (f"The next {n_zoom} image(s) are zoomed-in crops of the areas in question."
            if n_zoom else "")
    return f"""TASK: REFINE_DIAGRAM
The first image is the original diagram. {zoom}
Current transcription (JSON):
{graph_json}

A reviewer found these problems:
{issues_text}

Check each problem against the image. Fix the ones that are real, ignore the ones that are not.
Keep node ids stable for nodes that stay. Return the complete corrected transcription in the same
JSON format (direction, title, groups, nodes, edges).

{SHAPE_GUIDE}"""


def table(native_hint: str = "") -> str:
    return f"""TASK: TABLE
Transcribe the table in this image cell by cell.
- rows: list of rows, each a list of cell texts, left to right. Copy text exactly; use \\n for line
  breaks inside a cell. A merged cell appears once, at its top-left position; positions it covers
  are null.
- merges: every merged cell as {{"row": r, "col": c, "rowspan": n, "colspan": m}} (0-based).
- header_rows: how many rows at the top are headers.
- is_flow: true if the table is really a process/flowchart (arrows between cells, step numbers with
  "next"/"if yes"/"if no" columns, swimlanes), false for ordinary data.
{native_hint}
Return JSON: {{"header_rows": 1, "rows": [["..."]], "merges": [], "is_flow": false, "caption": ""}}"""


def table_to_flow(table_md: str) -> str:
    return f"""TASK: TABLE_TO_FLOW
This table describes a process (the image shows the original):
{table_md}

Convert it to a flowchart. Each step/activity becomes a node (exact text), decisions (questions,
yes/no branches) are shape "decision", start/end are "terminator", other steps "process".
Follow the arrows, step references ("go to 4", "next: 3", "if yes ... if no ...") and row order.
If the first column names roles/lanes, make one group per lane and put each node in its lane.
Return JSON: {{"direction": "TD", "groups": [], "nodes": [{{"id": "n1", "label": "...", "shape": "process", "group": null}}],
"edges": [{{"source": "n1", "target": "n2", "label": ""}}]}}"""


def critic_table(table_md: str) -> str:
    return f"""TASK: CRITIC_TABLE
Compare this transcription with the table in the image:
{table_md}

Check row and column counts, merged cells, and the text of every cell.
Return JSON: {{"verdict": "pass" | "fail", "issues": [{{"detail": "row 3 col 2 should be '...'"}}]}}"""


DESCRIBE_IMAGE = """TASK: DESCRIBE_IMAGE
This picture has no diagram or table to transcribe. Write a one- or two-sentence factual alt text
describing what it shows, and copy any visible text exactly.
Return JSON: {"alt": "...", "text": ""}"""


def native_text_hint(spans: list[str], limit: int = 120) -> str:
    if not spans:
        return ""
    words = "\n".join(f"- {s}" for s in spans[:limit])
    return ("The document's own text layer contains these strings inside this area; prefer their "
            f"exact spelling when they match what you see:\n{words}\n")


ORIENTATION = """TASK: ORIENTATION
Look at the text on this scanned page. How many degrees clockwise must the page be turned so the
text reads normally, left to right, top to bottom? 0 if it already reads normally.
Return JSON: {"rotation": 0 | 90 | 180 | 270}"""


# --------------------------------------------------------------------------- charts, pictures, pages

def positioned_text(spans: list[dict], limit: int = 150) -> str:
    """Document text with where it sits in the picture (x, y on 0-1000), so the
    model can pin each printed number to its bar, slice, point or region."""
    if not spans:
        return ""
    lines = [f'- "{s["text"]}" at ({s["x"]}, {s["y"]})' for s in spans[:limit]]
    return ("The document's own text layer has these strings in this picture, with their centre "
            "position (x, y from 0 to 1000 across the picture). Their spelling and numbers are exact: "
            "use them, and use the positions to decide which label each number belongs to:\n"
            + "\n".join(lines) + "\n")


def chart(context: str = "", positioned: str = "") -> str:
    return f"""TASK: CHART
This picture is a chart (bar, stacked bar, line, pie/donut, map with figures, waterfall, ...).
Read it the way an analyst would, then give its data.
{context}
- categories: what the values are spread over: x-axis labels (years, ...), pie/donut slices,
  map regions, waterfall steps. In order.
- series: one entry per data series (legend entries; a single unnamed series is fine). values has
  exactly one entry per category, in the same order; "" where that series has no value there.
- Copy only numbers printed on the chart. Axis tick labels (0, 50, 100, ...) and gridlines are
  NOT data. Never estimate a value from bar length or line height: if the chart prints no
  numbers, set values_shown to false and leave values "".
- Legend entries are series names, not rows. Footnotes go in notes.
- summary: one or two plain sentences with what the chart shows and its main message (trend,
  largest share, comparison), in the document's terms.
{positioned}
Return JSON: {{"chart_type": "bar", "title": "", "unit": "", "categories": ["..."],
"series": [{{"name": "", "values": ["..."]}}], "values_shown": true, "summary": "", "notes": []}}"""


def describe_image(context: str = "") -> str:
    return f"""TASK: DESCRIBE_IMAGE
This picture has no diagram, chart or table to transcribe. {context}
- alt: one factual sentence saying what it shows, in the document's context (e.g. a fighter jet
  and a satellite antenna test chamber on a defence slide, not "a stage with lights").
- text: only informative text written in the picture (names, titles, figures, captions); not logos
  or brand marks painted on objects. "" if none.
- decorative: true if it adds no information (logo, background texture, divider, icon).
Return JSON: {{"alt": "...", "text": "", "decorative": false}}"""


def compose_page(listing: str) -> str:
    return f"""TASK: COMPOSE_PAGE
The image is a whole page. Below are the pieces already extracted from it, each with an id, its
kind and its position on the page (x0,y0-x1,y1 from 0 to 1000):
{listing}

Write the plan for how a careful person would present this page in Markdown: the reading order,
and which pieces belong together. Look at the page layout, not only the list:
- label + value tiles ("Employees" above "54,000") -> one table: label | value
- a grid (row headings x column headings, e.g. MARKET/PRODUCT x divisions) -> one table
- people cards (photo + name + role) -> one table: name | role (the photos can be dropped)
- a legend or list of names next to their numbers (e.g. "Free Float" ... "73.6%") -> one table
- a sentence or bullet split over several pieces -> one paragraph or list
- everything else: keep, in reading order (title first, then the way the eye moves)

Plan steps, in output order:
{{"op": "keep", "ids": ["b1"]}}                         keep these pieces as they are
{{"op": "table", "ids": [...], "caption": "", "header": ["..."], "rows": [["..."]]}}
{{"op": "list", "ids": [...], "title": "", "items": ["..."]}}
{{"op": "paragraph", "ids": [...], "text": "..."}}
{{"op": "drop", "ids": [...], "reason": "duplicate | decoration | page furniture"}}

Rules:
- Every id appears in exactly one step.
- table/list/paragraph text must be copied from the pieces in its ids: no new words or numbers,
  no summaries. Keep every word of those pieces somewhere in the step.
- Pieces of kind table, chart or diagram may only be kept or dropped.
- Drop only exact duplicates, decoration, logos and page furniture (page numbers, footers).
Return JSON: {{"plan": [ ... ]}}"""
