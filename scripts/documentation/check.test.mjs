/** Exercise real parser acceptance and rejection while preserving literal examples. */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { checkDocument, createContext } from "./check.mjs";

test("the plain local and CI launchers use the declared Node runtime", () => {
  const source = readFileSync(new URL("../../.tool-versions", import.meta.url), "utf8");
  const version = source.match(/^nodejs\s+(\S+)$/m)?.[1];
  assert.ok(version);
  assert.equal(process.versions.node, version);
  const manifest = JSON.parse(readFileSync(new URL("package.json", import.meta.url), "utf8"));
  assert.equal(manifest.engines.node, `>=${version} <${Number(version.split(".")[0]) + 1}`);
});

test("math accepts GitHub delimiters and rejects invalid expressions", async () => {
  const context = await createContext("math");
  try {
    const valid = "# Sample\n\n$x^2$ and $`\\frac{1}{2}`$.\n\n$$\nx + y = 2\n$$\n\n```math\n\\sqrt{4}\n```\n";
    assert.deepEqual(await checkDocument(valid, "math", context), []);
    assert.equal((await checkDocument("$\\frac{1}{$\n", "math", context)).length, 2);
    assert.ok((await checkDocument("$$\nx^2\n", "math", context)).some((finding) => finding.message.includes("Unclosed")));
    const literals = "# Sample\n\nUse `$\\unknown$` literally.\n\n```text\n$$\n\\unknown\n```\n";
    assert.deepEqual(await checkDocument(literals, "math", context), []);
  } finally {
    context.close();
  }
});

test("math definitions do not leak into a later expression", async () => {
  const context = await createContext("math");
  try {
    assert.deepEqual(await checkDocument("$\\newcommand{\\privateexample}{1}\\privateexample$", "math", context), []);
    assert.equal((await checkDocument("$\\privateexample$", "math", context)).length, 2);
  } finally {
    context.close();
  }
});

test("Mermaid validates fenced and standalone diagrams while preserving other code", async () => {
  const previous = ["window", "document"].map((name) => Object.getOwnPropertyDescriptor(globalThis, name));
  const context = await createContext("mermaid");
  try {
    const valid = "```mermaid\nflowchart TD\n    A[Start] --> B[Finish]\n```\n";
    assert.deepEqual(await checkDocument(valid, "mermaid", context), []);
    assert.equal((await checkDocument("flowchart TD\nA --> [", "mermaid", context, true)).length, 1);
    assert.deepEqual(await checkDocument("```text\nflowchart TD\nA --> [\n```\n", "mermaid", context), []);
  } finally {
    context.close();
  }
  assert.deepEqual(["window", "document"].map((name) => Object.getOwnPropertyDescriptor(globalThis, name)), previous);
});

test("Markdown structure rejects skipped heading levels and ragged tables", async () => {
  const context = await createContext("structure");
  try {
    assert.deepEqual(await checkDocument("# Title\n\n## Section\n\nText.\n", "structure", context), []);
    assert.ok((await checkDocument("# Title\n\n### Skipped\n", "structure", context)).some((finding) => finding.message.startsWith("MD001")));
    const ragged = "# Title\n\n| A | B |\n| --- | --- |\n| 1 | 2 | 3 |\n";
    assert.ok((await checkDocument(ragged, "structure", context)).some((finding) => finding.message.startsWith("MD056")));
  } finally {
    context.close();
  }
});

test("Markdown structure accepts disclosure controls and rejects other inline HTML", async () => {
  const context = await createContext("structure");
  try {
    const disclosure = "# Study\n\n<details>\n<summary>Saved evidence</summary>\n\nA retained result.\n\n</details>\n";
    assert.deepEqual(await checkDocument(disclosure, "structure", context), []);
    const unsupported = "# Study\n\n<script>untrusted()</script>\n";
    assert.ok((await checkDocument(unsupported, "structure", context)).some((finding) => finding.message.startsWith("MD033")));
  } finally {
    context.close();
  }
});

test("prose checks grammar without joining words across literal code", async () => {
  const context = await createContext("prose");
  try {
    assert.equal((await checkDocument("# Sample\n\nRead the the result.\n", "prose", context)).length, 1);
    assert.equal((await checkDocument("# Sample\n\nUse an function.\n", "prose", context)).length, 1);
    assert.deepEqual(await checkDocument("# Sample\n\nRead the `the the` the result.\n\n```text\nan function\n```\n", "prose", context), []);
  } finally {
    context.close();
  }
});
