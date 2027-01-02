// TAUT's shared markdown renderer.
//
// Loaded by index.html (the app), share.html (the public read-only
// share page) and mobile.html (the in-app browser view), so a response
// renders identically everywhere. Every function here is a pure
// DOM-string builder: model output is always escaped first (see
// escapeHtml) and only known formatting tags are added around the
// escaped text, so model output can never inject raw HTML.

// A hex color named in a design reply - "Primary: #1E3A8A", "#fff",
// "#0000" - renders as a swatch chip: a rounded square of the real
// color beside the code itself, so "show me the palette for my site"
// answers with colors you can actually see. CSS takes all four hex
// lengths (#RGB / #RGBA / #RRGGBB / #RRGGBBAA) directly, and the
// pattern only admits "#", digits and a-f, so the captured value can
// drop into the style attribute untouched. The leading character class
// keeps the # away from places it is not a color: URLs and fragments
// ("x.com/#fff", "img.png#fff", "?c=#fff"), escaped entities ("&#39;")
// and "word-#glued" text.
const COLOR_CHIP_PATTERN =
    /(^|[^\w;/=.\-])(#[0-9a-fA-F]{8}|#[0-9a-fA-F]{6}|#[0-9a-fA-F]{4}|#[0-9a-fA-F]{3})(?![0-9a-fA-F])/g;
// An inline code span that is nothing but one hex color ("`#3B82F6`")
// keeps its code look and gains just a lone swatch dot beside it.
const EXACT_COLOR_PATTERN =
    /^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$/;

function buildColorChipHtml(hex)
{
    return (
        '<span class="md-color">'
        + `<span class="md-color-dot" style="background:${hex}"></span>`
        + `<span class="md-color-hex">${hex}</span>`
        + '</span>'
    );
}

function buildColorDotHtml(hex)
{
    return (
        '<span class="md-color md-color-solo">'
        + `<span class="md-color-dot" style="background:${hex}"></span>`
        + '</span>'
    );
}

function escapeHtml(text)
{
    return String(text)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

function renderInlineMarkdown(text)
{
    let html = escapeHtml(text);
    const code_spans = [];
    html = html.replace(/`([^`]+)`/g, (match, code) => {
        code_spans.push(code);
        return `\u0000${code_spans.length - 1}\u0000`;
    });
    html = html.replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>");
    html = html.replace(/(^|[^*\w])\*([^*\n]+)\*/g, "$1<i>$2</i>");
    // Colors become chips here: inline code is already lifted out to
    // placeholders (so code spans keep their own look), and link/image
    // markdown has not been turned into tags yet (so a "#fff" sitting in
    // a URL is still raw text the leading character class rejects).
    html = html.replace(
        COLOR_CHIP_PATTERN,
        (match, before, hex) => before + buildColorChipHtml(hex)
    );
    // A picture the model links ("![a cat](https://…/cat.png)") renders
    // as a real image in the chat — text and alt are already escaped,
    // and only http(s) URLs pass, so the old "! here it is" link-only
    // rendering is gone. Tags picked up along the way (bold, a color
    // chip) are stripped from the alt/title text: they are display
    // markup and would corrupt the attributes.
    html = html.replace(
        /!\[([^\]]*)\]\((https?:\/\/[^)\s]+)\)/g,
        (match, alt, url) => {
            const clean_alt = alt.replace(/<[^>]*>/g, "");
            return (
                `<img src="${url}" alt="${clean_alt}" title="${clean_alt}" `
                + 'loading="lazy" class="md-image">'
            );
        }
    );
    html = html.replace(
        /\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g,
        '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>'
    );
    html = html.replace(/\u0000(\d+)\u0000/g, (match, index) => {
        const code = code_spans[Number(index)];
        const dot = EXACT_COLOR_PATTERN.test(code)
            ? buildColorDotHtml(code)
            : "";
        return `<code>${code}</code>${dot}`;
    });
    return html;
}

function buildCodeBlockHtml(language, code)
{
    const safe_language = escapeHtml(language || "code");
    return (
        '<div class="code-block">'
        + `<div class="code-head"><span class="code-lang">${safe_language}</span>`
        + '<button type="button" class="code-copy">Copy</button></div>'
        + `<pre><code>${escapeHtml(code)}</code></pre></div>`
    );
}

function buildTableHtml(header, rows)
{
    const head = header.map(cell => `<th>${cell}</th>`).join("");
    const body = rows.map(
        row => `<tr>${row.map(cell => `<td>${cell}</td>`).join("")}</tr>`
    ).join("");
    return (
        '<div class="md-table-wrap"><table class="md-table">'
        + `<thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`
    );
}

function splitTableRow(line)
{
    return line
        .replace(/^\s*\|/, "")
        .replace(/\|\s*$/, "")
        .split("|")
        .map(cell => renderInlineMarkdown(cell.trim()));
}

function isTableSeparator(line)
{
    return line.includes("-") && /^[\s|:-]+$/.test(line);
}

function renderMarkdown(source)
{
    const lines = String(source ?? "").split(/\r?\n/);
    const out = [];
    let paragraph = [];
    let list = null;          // {type: "ul"|"ol", items: []}
    let quote_lines = null;
    let table = null;         // {header: [], rows: []}
    let code_lines = null;    // non-null while inside a ``` fence
    let code_language = "";

    const flushParagraph = () => {
        if (paragraph.length) {
            out.push(`<p>${paragraph.map(renderInlineMarkdown).join("<br>")}</p>`);
            paragraph = [];
        }
    };
    const flushList = () => {
        if (list) {
            const items = list.items
                .map(item => `<li>${renderInlineMarkdown(item)}</li>`)
                .join("");
            out.push(`<${list.type}>${items}</${list.type}>`);
            list = null;
        }
    };
    const flushQuote = () => {
        if (quote_lines) {
            out.push(`<blockquote>${renderMarkdown(quote_lines.join("\n"))}</blockquote>`);
            quote_lines = null;
        }
    };
    const flushTable = () => {
        if (table) {
            out.push(buildTableHtml(table.header, table.rows));
            table = null;
        }
    };
    const flushBlocks = () => {
        flushParagraph();
        flushList();
        flushQuote();
        flushTable();
    };

    for (let i = 0; i < lines.length; i++) {
        const line = lines[i];
        const trimmed = line.trim();

        if (code_lines !== null) {
            if (/^\s*```/.test(line)) {
                out.push(buildCodeBlockHtml(code_language, code_lines.join("\n")));
                code_lines = null;
                code_language = "";
            } else {
                code_lines.push(line);
            }
            continue;
        }

        const fence = line.match(/^\s*```(\S*)\s*$/);
        if (fence) {
            flushBlocks();
            code_lines = [];
            code_language = fence[1] || "";
            continue;
        }

        // A table starts at a | line whose next line is a separator.
        if (!table && trimmed.includes("|") && i + 1 < lines.length) {
            const next = lines[i + 1].trim();
            if (next.includes("|") && isTableSeparator(next)) {
                flushBlocks();
                table = {header: splitTableRow(trimmed), rows: []};
                i += 1; // consume the separator row
                continue;
            }
        }
        if (table) {
            if (trimmed.includes("|")) {
                if (!isTableSeparator(trimmed)) {
                    table.rows.push(splitTableRow(trimmed));
                }
                continue;
            }
            flushTable();
        }

        if (!trimmed) {
            flushBlocks();
            continue;
        }

        const heading = line.match(/^(#{1,6})\s+(.*)$/);
        if (heading) {
            flushBlocks();
            out.push(
                `<h${heading[1].length}>${renderInlineMarkdown(heading[2])}</h${heading[1].length}>`
            );
            continue;
        }

        if (/^\s*(---+|\*\*\*+)\s*$/.test(line)) {
            flushBlocks();
            out.push("<hr>");
            continue;
        }

        const quote = line.match(/^\s*>\s?(.*)$/);
        if (quote) {
            flushParagraph();
            flushList();
            flushTable();
            if (!quote_lines) quote_lines = [];
            quote_lines.push(quote[1]);
            continue;
        }

        const unordered = line.match(/^\s*[-*]\s+(.*)$/);
        if (unordered) {
            flushParagraph();
            flushQuote();
            flushTable();
            if (!list || list.type !== "ul") {
                flushList();
                list = {type: "ul", items: []};
            }
            list.items.push(unordered[1]);
            continue;
        }

        const ordered = line.match(/^\s*\d+[.)]\s+(.*)$/);
        if (ordered) {
            flushParagraph();
            flushQuote();
            flushTable();
            if (!list || list.type !== "ol") {
                flushList();
                list = {type: "ol", items: []};
            }
            list.items.push(ordered[1]);
            continue;
        }

        flushList();
        flushQuote();
        flushTable();
        paragraph.push(line);
    }

    if (code_lines !== null) {
        // A still-open fence (mid-stream chunk) renders what we have.
        out.push(buildCodeBlockHtml(code_language, code_lines.join("\n")));
    }
    flushBlocks();
    return out.join("");
}
