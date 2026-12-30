"""Render the investment report's Markdown subset as standalone, offline HTML.

@author cylovelife
"""

import re
from html import escape
from itertools import groupby

_ACTIONS = {"卖出": "sell", "观察": "watch"}


def _inline(text: str) -> str:
    html = escape(text)
    html = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", html)


def _kind(line: str) -> str:
    if line.startswith("|"):
        return "table"
    if line.rstrip() == ">" or line.startswith("> "):
        return "quote"
    if line.lstrip().startswith("- "):
        return "list"
    return "text"


def _table(lines: list[str], brief: bool) -> str:
    rows = []
    labels = []
    for line in lines:
        cells = [
            c.strip().replace(r"\|", "|") for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))
        ]
        if all(re.fullmatch(r":?-+:?", c) for c in cells):
            continue
        header = not rows
        if header:
            labels = cells
        tag = "th" if header else "td"
        values = []
        for i, cell in enumerate(cells):
            value = _inline(cell)
            if brief and not header and i == 0 and cell in _ACTIONS:
                value = f'<span class="{_ACTIONS[cell]}">{value}</span>'
            label = ""
            if brief and not header and i < len(labels):
                label = f' data-label="{escape(labels[i])}"'
            values.append(f"<{tag}{label}>{value}</{tag}>")
        rows.append("<tr>" + "".join(values) + "</tr>")
    if not rows:
        return ""
    layout = "stack" if brief and "标的" in labels else "grid"
    return (
        f'<div class="scroll {layout}"><table><thead>'
        + rows[0]
        + "</thead><tbody>"
        + "".join(rows[1:])
        + "</tbody></table></div>"
    )


def _text(line: str) -> str:
    if line.startswith("# "):
        name, *meta = line[2:].split(" · ")
        return f"<header><h1>{escape(name)}</h1><span>{escape(' · '.join(meta))}</span></header>"
    if line.startswith("## "):
        return f"<h2>{_inline(line[3:])}</h2>"
    if line.startswith("### "):
        return f"<h3>{_inline(line[4:])}</h3>"
    if line.startswith("**免责声明**"):
        return f"<footer>{_inline(line)}</footer>"
    # Only the generated sibling report is a link. Source strings cannot inject URLs.
    link = re.fullmatch(r"\[查看完整版报告\]\((report_\d{4}-\d{2}-\d{2}\.full)\.md\)", line)
    if link:
        return f'<a href="{link[1]}.html">查看完整版报告 →</a>'
    return f"<p>{_inline(line)}</p>" if line else ""


def _blocks(lines: list[str], brief: bool) -> str:
    out = []
    for kind, block in groupby(lines, key=_kind):
        if kind == "table":
            out.append(_table(list(block), brief))
        elif kind == "quote":
            content = [line[1:].strip() for line in block]
            if any(content):
                out.append("<blockquote>" + _blocks(content, brief) + "</blockquote>")
        elif kind == "list":
            items = "".join(f"<li>{_inline(line.lstrip()[2:])}</li>" for line in block)
            out.append(f"<ul>{items}</ul>")
        else:
            out.extend(_text(line.strip()) for line in block if line.strip())
    return "\n".join(out)


def render_html(title: str, md: str, brief: bool = False) -> str:
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title><link rel="icon" href="data:,">
<style>{_CSS}</style></head>
<body class="{"brief" if brief else "full"}"><main>
{_blocks(md.splitlines(), brief)}
</main></body></html>"""


_CSS = """
* { box-sizing: border-box; }
body { margin:0; font:15px/1.65 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;
       background:#f4f6f8; color:#38485a; font-variant-numeric:tabular-nums; }
main { margin:24px auto; max-width:1180px; padding:28px 42px 24px; background:white;
       border-top:4px solid #107467; overflow-wrap:anywhere; }
.brief main { max-width:1056px; }
header { display:flex; flex-wrap:wrap; align-items:baseline; justify-content:space-between;
         gap:6px 16px; padding-bottom:17px; border-bottom:1px solid #dce3e8; }
h1,h2,h3,strong { color:#162e41; }
h1 { margin:0; font-size:25px; line-height:1.4; letter-spacing:.02em; }
header span { color:#576d7b; font-size:14px; }
h2 { font-size:18px; margin:26px 0 9px; line-height:1.4; }
h2::before { content:""; display:inline-block; height:.84em; width:4px; border-radius:1px;
             background:#107467; margin:0 10px 0 0; vertical-align:-.04em; }
h3 { font-size:16px; margin:18px 0 8px; }
p,ul { margin:6px 0; }
ul { padding-left:1.3em; }
li { margin:3px 0; }
.brief h2:first-of-type + p { font-size:17px; color:#223b4b; }
.brief strong { color:#09695e; }
blockquote { background:#fff6e5; color:#864806; font-size:14px; padding:9px 14px;
             border-radius:6px; margin:12px 0; }
blockquote > :first-child { margin-top:0; }
blockquote > :last-child { margin-bottom:0; }
.scroll { overflow-x:auto; margin:12px 0; border:1px solid #dce4e8; border-radius:8px; }
table { border-collapse:collapse; width:100%; font-size:14px; line-height:1.5; }
th { color:#385466; background:#eff4f6; font-weight:600; }
td,th { text-align:left; padding:9px 12px; white-space:nowrap; }
td { border-top:1px solid #e5ebee; }
td:first-child { font-weight:500; color:#1f3a49; }
.full td:last-child { white-space:normal; min-width:8em; }
tr:hover td { background:#f7fbfa; }
.scroll + p { font-size:13px; color:#576d7b; }
code { background:#eff3f5; font-size:.93em; padding:1px 5px; border-radius:3px; }
.sell,.watch { background:#edf1ff; color:#2441a5; padding:3px 9px; border-radius:5px; }
.watch { background:#fff5df; color:#814602; }
a { display:inline-block; margin-top:6px; color:#09695e; font-weight:600; text-underline-offset:4px; }
footer { color:#637383; font-size:12px; margin-top:22px; border-top:1px solid #dce3e8; padding-top:14px; }
footer strong,.brief footer strong { color:inherit; }
@media(max-width:800px) {
  main { margin:0; padding:20px 16px; }
  h1 { font-size:22px; }
  h2 { font-size:17px; margin-top:22px; }
  header span, table { font-size:13px; }
  td,th { padding:8px 10px; }
  .brief .grid :is(td,th) { padding:8px 5px; font-size:12px; }
  .brief .grid :is(td,th):not(:first-child) { text-align:right; }
  .stack table, .stack tbody { display:block; }
  .stack thead { position:absolute; clip-path:inset(50%); width:1px; height:1px; overflow:hidden; }
  .stack tr { display:flex; align-items:baseline; gap:3px 14px; flex-wrap:wrap; padding:12px; }
  .stack tr + tr { border-top:1px solid #dce4e8; }
  .stack td { display:block; padding:0; border:0; white-space:normal; }
  .stack td::before { content:attr(data-label) " "; color:#657989; font-size:12px; }
  .stack td[data-label="标的"] { order:-1; width:100%; font-weight:600; font-size:14px; margin-bottom:2px; }
  .stack td[data-label="标的"]::before { content:none; }
  .stack td:is([data-label="观察依据"],[data-label="风险参考"],[data-label="依据"]) { width:100%; }
}
@media print {
  main { margin:0; padding:0; }
  h2,h3 { break-after:avoid; }
  tr { break-inside:avoid; }
  table { font-size:10px; }
  td,th { white-space:normal; padding:4px; }
  .scroll { overflow:visible; }
}
"""
