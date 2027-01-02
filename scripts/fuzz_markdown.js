// Hostile-input fuzz of the renderer: it must never throw.
const fs = require("fs");
eval(fs.readFileSync("/home/z/my-project/taut/frontend/js/markdown.js", "utf8"));

const cases = [
    "#".repeat(500),
    "#fff ".repeat(2000),
    "#" + "f".repeat(10000),
    "## " + "#1E3A8A ".repeat(500),
    "| a | b |\n|---|---|\n| #fff | `#ada` | #1234 |",
    "![#ff0000 alt](https://x.com/#fff.png) and [#abc](https://y.z/#def)",
    "`" + "#fff` `#zzz` `".repeat(100),
    "\u0000\u0000\u0000 #fff \u0000\u0000\u0000",
    "emoji \u{1F600} colors #fff 中文 #abc123 RTL مرحبا",
    "**#fff** *#ada* ***#123456*** ####",
    "> #fff quote\n> `#ada` code",
    "&amp;#39; &#39; &#x27; &lt;#fff&gt; #ff0000",
    "a".repeat(100000) + " #fff",
    "#FFFf #ffff #fffff #ffffff #fffffff #ffffffff #fffffffff",
    "[](https://x.com/#fff) [ ](https://x.com) #fff",
    "`` #fff `` ``` #fff ```",
];

let failures = 0;
for (const [index, source] of cases.entries()) {
    const start = Date.now();
    try {
        const html = String(renderMarkdown(source));
        if (!html.length) throw new Error("empty output");
        const ms = Date.now() - start;
        if (ms > 3000) {
            console.log(`case ${index}: SLOW (${ms}ms)`);
            failures++;
        }
    } catch (error) {
        console.log(`case ${index} THREW: ${error.message}`);
        failures++;
    }
}
console.log(`fuzz: ${cases.length} cases, ${failures} failures`);
console.log(failures === 0 ? "FUZZ PASS — renderer never throws" : "FUZZ FAIL");
process.exit(failures ? 1 : 0);
