/** Validate maintained Markdown with published parsers and grammar rules. */
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { parseArgs } from "node:util";
import remarkFrontmatter from "remark-frontmatter";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import remarkParse from "remark-parse";
import { unified } from "unified";

const root = fileURLToPath(new URL("../../", import.meta.url));
const modes = ["math", "mermaid", "structure", "prose"];
const parser = unified().use(remarkParse).use(remarkFrontmatter).use(remarkGfm).use(remarkMath);

/**
 * Visit a Markdown tree without treating literal content as instructions.
 * @param {object} node Current syntax node.
 * @returns {Iterable<object>} Current node and its descendants in source order.
 */
function* nodes(node) {
  yield node;
  for (const child of node.children ?? []) yield* nodes(child);
}

/**
 * Compile math with both engines without rendering fonts or loading network resources.
 * @returns {Promise<Function>} Independent-expression syntax validator.
 */
async function mathValidator() {
  const [{ default: katex }, { mathjax }, { TeX }, { liteAdaptor }, { RegisterHTMLHandler }, { STATE }] = await Promise.all([
    import("katex"),
    import("@mathjax/src/js/mathjax.js"),
    import("@mathjax/src/js/input/tex.js"),
    import("@mathjax/src/js/adaptors/liteAdaptor.js"),
    import("@mathjax/src/js/handlers/html.js"),
    import("@mathjax/src/js/core/MathItem.js"),
  ]);
  await import("@mathjax/src/js/input/tex/ams/AmsConfiguration.js");
  await import("@mathjax/src/js/input/tex/newcommand/NewcommandConfiguration.js");
  RegisterHTMLHandler(liteAdaptor());
  return (expression, display) => {
    const errors = [];
    try {
      katex.renderToString(expression, { displayMode: display, throwOnError: true, trust: false, macros: {} });
    } catch {
      errors.push("KaTeX syntax error");
    }
    try {
      // A new input context prevents macro definitions from leaking between expressions.
      const tex = new TeX({
        packages: ["base", "ams", "newcommand"],
        formatError: (_jax, error) => { throw error; },
      });
      mathjax.document("", { InputJax: tex }).convert(expression, { display, end: STATE.COMPILED });
    } catch {
      errors.push("MathJax syntax error");
    }
    return errors;
  };
}

/**
 * Prepare only the requested parser and its explicitly owned resources.
 * @param {string} mode Selected check family.
 * @returns {Promise<object>} Parser context with a cleanup operation.
 */
export async function createContext(mode) {
  if (mode === "math") return { math: await mathValidator(), close() {} };
  if (mode === "mermaid") {
    const { JSDOM } = await import("jsdom");
    const dom = new JSDOM("");
    const previous = ["window", "document"].map((name) => [name, Object.getOwnPropertyDescriptor(globalThis, name)]);
    // Restore the caller's globals as well as closing the temporary document.
    const close = () => {
      dom.window.close();
      for (const [name, descriptor] of previous) {
        if (descriptor) Object.defineProperty(globalThis, name, descriptor);
        else delete globalThis[name];
      }
    };
    try {
      Object.defineProperty(globalThis, "window", { value: dom.window, writable: true, configurable: true });
      Object.defineProperty(globalThis, "document", { value: dom.window.document, writable: true, configurable: true });
      const { default: mermaid } = await import("mermaid");
      mermaid.initialize({ startOnLoad: false, securityLevel: "strict" });
      return { mermaid, close };
    } catch (error) {
      close();
      throw error;
    }
  }
  if (mode === "structure") {
    const { lint } = await import("markdownlint/sync");
    return { lint, close() {} };
  }
  if (mode === "prose") {
    const [{ retext }, { default: repeated }, { default: article }] = await Promise.all([
      import("retext"), import("retext-repeated-words"), import("retext-indefinite-article"),
    ]);
    return { prose: retext().use(repeated).use(article), close() {} };
  }
  throw new Error("Unknown documentation check");
}

/**
 * Retain prose while separating literals, images and non-prose source blocks.
 * @param {object} node Markdown node.
 * @returns {string} Human-readable text with literal boundaries preserved.
 */
function proseText(node) {
  if (node.type === "text") return node.value;
  if (["code", "inlineCode", "math", "inlineMath", "html", "yaml", "image"].includes(node.type)) return "\n\n";
  return (node.children ?? []).map(proseText).join("");
}

/**
 * Validate one explicit document without reading files or changing caller-owned inputs.
 * @param {string} source Source text.
 * @param {string} mode Selected check family.
 * @param {object} context Prepared validators and owned resource boundary.
 * @param {boolean} standalone Whether the whole input is a Mermaid source file.
 * @returns {Promise<object[]>} One-based line and diagnostic records.
 */
export async function checkDocument(source, mode, context, standalone = false) {
  const findings = [];
  const tree = standalone ? { type: "code", lang: "mermaid", value: source } : parser.parse(source);
  if (mode === "structure") {
    // Permit GitHub's requested disclosure controls while retaining the inline-HTML rule for other elements.
    // mdformat owns line wrapping and aligned tables; semantic Markdown rules stay enabled.
    const results = context.lint({
      strings: { document: source },
      config: { default: true, MD013: false, MD033: { allowed_elements: ["details", "summary"] } },
    });
    return results.document.map((error) => ({ line: error.lineNumber, message: `${error.ruleNames[0]} ${error.ruleDescription}` }));
  }
  for (const node of nodes(tree)) {
    const line = node.position?.start.line ?? 1;
    if (mode === "math" && (["math", "inlineMath"].includes(node.type) || (node.type === "code" && node.lang === "math"))) {
      const raw = source.slice(node.position.start.offset, node.position.end.offset);
      if (node.type === "math" && !/\n\s*\${2,}\s*$/.test(raw)) {
        findings.push({ line, message: "Unclosed display math fence" });
      }
      // GitHub also supports inline math inside a single pair of backticks.
      const expression = node.type === "inlineMath" && /^`[^`]*`$/.test(node.value) ? node.value.slice(1, -1) : node.value;
      for (const message of context.math(expression, node.type !== "inlineMath")) findings.push({ line, message });
    }
    if (mode === "mermaid" && node.type === "code" && node.lang === "mermaid") {
      try {
        await context.mermaid.parse(node.value);
      } catch {
        findings.push({ line, message: "Mermaid syntax error" });
      }
    }
    if (mode === "prose" && ["paragraph", "heading"].includes(node.type)) {
      const result = await context.prose.process(proseText(node));
      for (const message of result.messages) findings.push({ line, message: message.reason });
    }
  }
  return findings;
}

/**
 * Inventory maintained sources through Git, including intended untracked additions.
 * @param {string} mode Selected check family.
 * @returns {string[]} Sorted repository-relative input paths.
 */
function sourcePaths(mode) {
  const output = execFileSync("git", ["ls-files", "-z", "--cached", "--others", "--exclude-standard"], { cwd: root, encoding: "utf8" });
  return [...new Set(output.split("\0"))].filter((path) => /\.(md|markdown)$/i.test(path) || (mode === "mermaid" && /\.(mmd|mermaid)$/i.test(path))).sort();
}

/**
 * Run a bounded, offline source check with audit logs on stderr.
 * @returns {Promise<number>} Zero for success, one for findings; setup errors are caller-owned.
 */
async function main() {
  const args = parseArgs({ options: { debug: { type: "boolean", default: false } }, allowPositionals: true });
  const [mode] = args.positionals;
  if (args.positionals.length !== 1 || !modes.includes(mode)) throw new Error("Expected math, mermaid, structure or prose");
  const paths = sourcePaths(mode);
  console.error(`INFO Starting ${mode} check for ${paths.length} maintained documents`);
  const context = await createContext(mode);
  let count = 0;
  try {
    for (const path of paths) {
      if (args.values.debug) console.error(`DEBUG Checking ${path}`);
      const findings = await checkDocument(readFileSync(resolve(root, path), "utf8"), mode, context, /\.(mmd|mermaid)$/i.test(path));
      for (const finding of findings) console.error(`ERROR ${path}:${finding.line}: ${finding.message}`);
      count += findings.length;
    }
  } finally {
    context.close();
  }
  console.error(`INFO Completed ${mode} check: ${count} findings`);
  return count ? 1 : 0;
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  try {
    process.exitCode = await main();
  } catch (error) {
    console.error(`ERROR Documentation check failed (${error instanceof Error ? error.name : "unknown error"})`);
    process.exitCode = 2;
  }
}
