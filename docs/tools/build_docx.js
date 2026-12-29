// Сборка документа ЕСПД (.docx) из JSON: node build_docx.js doc.json out.docx
const fs = require("fs");
const path = require("path");
const D = require("docx");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun,
  Header, AlignmentType, LevelFormat, HeadingLevel, WidthType, BorderStyle,
  ShadingType, PageNumber, TableOfContents, VerticalAlign,
} = D;

const spec = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const out = process.argv[3];
const FONT = "Times New Roman";
const MONO = "Courier New";
const PAGE_W = 11906, PAGE_H = 16838;
const M = { top: 1134, bottom: 1134, left: 1701, right: 567 }; // 20/20/30/10 мм
const TEXT_W = PAGE_W - M.left - M.right; // 9638
const INDENT = 709; // 1,25 см

// ---------- разбор **жирного** и `кода` в тексте
function runs(text, base = {}) {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/).filter((s) => s !== "");
  return parts.map((s) => {
    if (s.startsWith("**")) return new TextRun({ ...base, text: s.slice(2, -2), bold: true });
    if (s.startsWith("`")) return new TextRun({ ...base, text: s.slice(1, -1), font: MONO, size: (base.size || 28) - 2 });
    return new TextRun({ ...base, text: s });
  });
}

const para = (text, opts = {}) => new Paragraph({ children: runs(text, opts.run || {}), ...opts.p });
const center = (text, run = {}, p = {}) =>
  new Paragraph({ alignment: AlignmentType.CENTER, indent: { firstLine: 0 }, children: runs(text, run), ...p });
const left = (text, run = {}, p = {}) =>
  new Paragraph({ alignment: AlignmentType.LEFT, indent: { firstLine: 0 }, children: runs(text, run), ...p });
const gap = (n = 1) => Array.from({ length: n }, () => new Paragraph({ indent: { firstLine: 0 }, children: [] }));

// ---------- нумерация списков
const numberingConfig = [{
  reference: "dash",
  levels: [{ level: 0, format: LevelFormat.BULLET, text: "–", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: INDENT + 284, hanging: 284 } } } }],
}];
let olCount = 0;
function newOl() {
  const ref = `ol${++olCount}`;
  numberingConfig.push({
    reference: ref,
    levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1)", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: INDENT + 340, hanging: 340 } } } }],
  });
  return ref;
}

// ---------- содержимое
const body = [];
const h = [0, 0, 0];
let tableNo = 0, figNo = 0, firstHeading = true;
const headingLevels = [HeadingLevel.HEADING_1, HeadingLevel.HEADING_2, HeadingLevel.HEADING_3];

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}

for (const b of spec.blocks) {
  if (b.type === "h1" || b.type === "h2" || b.type === "h3") {
    const lvl = Number(b.type[1]) - 1;
    h[lvl] += 1;
    for (let i = lvl + 1; i < 3; i++) h[i] = 0;
    const num = h.slice(0, lvl + 1).join(".") + ".";
    const text = lvl === 0 ? b.text.toUpperCase() : b.text;
    body.push(new Paragraph({
      heading: headingLevels[lvl], pageBreakBefore: firstHeading,
      children: [new TextRun({ text: `${num} ${text}` })],
    }));
    firstHeading = false;
  } else if (b.type === "p") {
    body.push(para(b.text));
  } else if (b.type === "ul") {
    for (const item of b.items)
      body.push(new Paragraph({ numbering: { reference: "dash", level: 0 }, indent: { firstLine: 0 }, children: runs(item) }));
  } else if (b.type === "ol") {
    const ref = newOl();
    for (const item of b.items)
      body.push(new Paragraph({ numbering: { reference: ref, level: 0 }, indent: { firstLine: 0 }, children: runs(item) }));
  } else if (b.type === "code") {
    for (const line of b.text.split("\n"))
      body.push(new Paragraph({
        indent: { left: INDENT, firstLine: 0 }, alignment: AlignmentType.LEFT,
        spacing: { line: 240, before: 0, after: 0 },
        shading: { type: ShadingType.CLEAR, fill: "F2F2F2" },
        children: [new TextRun({ text: line === "" ? " " : line, font: MONO, size: 21 })],
      }));
    body.push(new Paragraph({ spacing: { line: 240, after: 120 }, children: [] }));
  } else if (b.type === "table") {
    tableNo += 1;
    body.push(new Paragraph({
      keepNext: true, indent: { firstLine: 0 }, alignment: AlignmentType.LEFT,
      spacing: { line: 360, before: 120, after: 60 },
      children: [new TextRun({ text: `Таблица ${tableNo} — ${b.caption}` })],
    }));
    const sum = b.widths.reduce((a, c) => a + c, 0);
    const cols = b.widths.map((w) => Math.round((TEXT_W * w) / sum));
    cols[cols.length - 1] += TEXT_W - cols.reduce((a, c) => a + c, 0);
    const border = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
    const borders = { top: border, bottom: border, left: border, right: border };
    const cell = (text, i, header) => new TableCell({
      borders, width: { size: cols[i], type: WidthType.DXA },
      margins: { top: 40, bottom: 40, left: 80, right: 80 },
      verticalAlign: VerticalAlign.CENTER,
      shading: header ? { type: ShadingType.CLEAR, fill: "EDEDED" } : undefined,
      children: String(text).split("\n").map((line) => new Paragraph({
        alignment: header ? AlignmentType.CENTER : AlignmentType.LEFT,
        indent: { firstLine: 0 }, spacing: { line: 240, before: 0, after: 0 },
        children: runs(line, { size: 24, bold: header }),
      })),
    });
    body.push(new Table({
      width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: cols,
      rows: [
        new TableRow({ tableHeader: true, cantSplit: true, children: b.head.map((t, i) => cell(t, i, true)) }),
        ...b.rows.map((r) => new TableRow({ cantSplit: true, children: r.map((t, i) => cell(t, i, false)) })),
      ],
    }));
    body.push(new Paragraph({ spacing: { line: 240, after: 120 }, children: [] }));
  } else if (b.type === "fig") {
    figNo += 1;
    const file = path.join(spec.images_dir, b.file);
    const size = pngSize(file);
    const width = Math.min(b.width || 600, 600);
    const height = Math.round((size.h * width) / size.w);
    body.push(new Paragraph({
      keepNext: true, alignment: AlignmentType.CENTER, indent: { firstLine: 0 },
      spacing: { before: 120, after: 60, line: 240 },
      children: [new ImageRun({ type: "png", data: fs.readFileSync(file),
        transformation: { width, height },
        altText: { title: b.caption, description: b.caption, name: b.file } })],
    }));
    body.push(center(`Рисунок ${figNo} — ${b.caption}`, {}, { spacing: { after: 200, line: 360 } }));
  }
}

// ---------- титульная часть
const code = spec.designation;
const sigBorder = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const noBorders = { top: sigBorder, bottom: sigBorder, left: sigBorder, right: sigBorder };
function sigCell(lines, w) {
  return new TableCell({
    borders: noBorders, width: { size: w, type: WidthType.DXA },
    margins: { top: 40, bottom: 40, left: 80, right: 80 },
    children: lines.map((t) => left(t, { size: 24 }, { spacing: { line: 300, after: 80 } })),
  });
}
const half = Math.floor(TEXT_W / 2);
const programName = spec.program.toUpperCase();
const approval = [
  ...gap(1),
  center("ЛИСТ УТВЕРЖДЕНИЯ", { bold: true }, { spacing: { before: 600, after: 240 } }),
  center(programName, { bold: true }, { spacing: { after: 240 } }),
  center(spec.doc_title.toUpperCase(), { bold: true }, { spacing: { after: 240 } }),
  center(`${code}-ЛУ`, {}, { spacing: { after: 240 } }),
  center(`Листов ${spec.pages}`, {}, { spacing: { after: 700 } }),
  new Table({
    width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: [half, TEXT_W - half],
    rows: [new TableRow({ children: [
      sigCell(["СОГЛАСОВАНО", "Представитель организации-заказчика", "[должность]", "", "_______________ [И. О. Фамилия]", "«___» ______________ " + spec.year + " г."], half),
      sigCell(["УТВЕРЖДАЮ", "Представитель организации-разработчика", "Автор программы", "", "_______________ " + spec.author, "«___» ______________ " + spec.year + " г."], TEXT_W - half),
    ] })],
  }),
  ...gap(1),
  new Table({
    width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: [half, TEXT_W - half],
    rows: [new TableRow({ children: [
      sigCell(["Нормоконтролёр", "_______________ [И. О. Фамилия]"], half),
      sigCell([""], TEXT_W - half),
    ] })],
  }),
  center(spec.year, {}, { spacing: { before: 1500 } }),
];

const titlePage = [
  left("Утвержден", {}, { spacing: { after: 0 } }),
  left(`${code}-ЛУ`, {}, { spacing: { after: 0 } }),
  ...gap(7),
  center(programName, { bold: true }, { spacing: { after: 360 } }),
  center(spec.doc_title.toUpperCase(), { bold: true }, { spacing: { after: 360 } }),
  center(code, {}, { spacing: { after: 360 } }),
  center(`Листов ${spec.pages}`, {}, { spacing: { after: 0 } }),
  ...gap(9),
  center(spec.year, {}, {}),
];

// ---------- информационная часть
const info = [
  new Paragraph({ pageBreakBefore: true, alignment: AlignmentType.CENTER, indent: { firstLine: 0 },
    spacing: { after: 240 }, children: [new TextRun({ text: "АННОТАЦИЯ", bold: true })] }),
  ...spec.annotation.map((t) => para(t)),
  new Paragraph({ pageBreakBefore: true, alignment: AlignmentType.CENTER, indent: { firstLine: 0 },
    spacing: { after: 240 }, children: [new TextRun({ text: "СОДЕРЖАНИЕ", bold: true })] }),
  new TableOfContents("Содержание", { hyperlink: true, headingStyleRange: "1-2" }),
];

// ---------- лист регистрации изменений
const rb = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const rbs = { top: rb, bottom: rb, left: rb, right: rb };
const regHead = ["Изм.", "изменённых", "заменённых", "новых", "аннулированных", "Всего листов в докум.", "№ докум.", "Входящий № сопроводит. докум. и дата", "Подп.", "Дата"];
const regW = [600, 1000, 1000, 800, 1200, 1000, 900, 1500, 800, 838];
const regCell = (t, i, header) => new TableCell({
  borders: rbs, width: { size: regW[i], type: WidthType.DXA },
  margins: { top: 40, bottom: 40, left: 40, right: 40 },
  children: [new Paragraph({ alignment: AlignmentType.CENTER, indent: { firstLine: 0 }, spacing: { line: 240 },
    children: [new TextRun({ text: t, size: 20, bold: header })] })],
});
const registration = [
  new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, alignment: AlignmentType.CENTER,
    indent: { firstLine: 0 }, children: [new TextRun({ text: "ЛИСТ РЕГИСТРАЦИИ ИЗМЕНЕНИЙ" })] }),
  new Paragraph({ indent: { firstLine: 0 }, spacing: { line: 240, after: 120 },
    children: [new TextRun({ text: "Номера листов (страниц)", size: 24 })], alignment: AlignmentType.CENTER }),
  new Table({
    width: { size: regW.reduce((a, c) => a + c, 0), type: WidthType.DXA }, columnWidths: regW,
    rows: [
      new TableRow({ tableHeader: true, children: regHead.map((t, i) => regCell(t, i, true)) }),
      ...Array.from({ length: 8 }, () => new TableRow({ height: { value: 500, rule: "atLeast" }, children: regW.map((_, i) => regCell("", i, false)) })),
    ],
  }),
];

// ---------- сборка
const pageProps = { page: { size: { width: PAGE_W, height: PAGE_H }, margin: { top: M.top, bottom: M.bottom, left: M.left, right: M.right, header: 567 } } };
const header = new Header({ children: [
  new Paragraph({ alignment: AlignmentType.CENTER, indent: { firstLine: 0 }, spacing: { line: 240, after: 0 },
    children: [new TextRun({ children: [PageNumber.CURRENT], size: 24 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, indent: { firstLine: 0 }, spacing: { line: 240, after: 120 },
    children: [new TextRun({ text: code, size: 24 })] }),
] });

const mkHeading = (size, extra = {}) => ({
  run: { font: FONT, size, bold: true, color: "000000" },
  paragraph: { spacing: { before: 240, after: 120, line: 360 }, keepNext: true, indent: { firstLine: INDENT }, ...extra },
});

const doc = new Document({
  creator: spec.author, title: `${spec.program}. ${spec.doc_title}`,
  description: `${code}. ${spec.gost}`,
  features: { updateFields: true },
  styles: {
    default: { document: { run: { font: FONT, size: 28 }, paragraph: { spacing: { line: 360, after: 0 }, alignment: AlignmentType.JUSTIFIED, indent: { firstLine: INDENT } } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, ...mkHeading(28, { alignment: AlignmentType.LEFT, outlineLevel: 0 }) },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, ...mkHeading(28, { alignment: AlignmentType.LEFT, outlineLevel: 1 }) },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true, ...mkHeading(28, { alignment: AlignmentType.LEFT, outlineLevel: 2 }) },
    ],
  },
  numbering: { config: numberingConfig },
  sections: [
    { properties: pageProps, children: [...approval, new Paragraph({ pageBreakBefore: true, indent: { firstLine: 0 }, children: [] }), ...titlePage] },
    { properties: { ...pageProps, page: { ...pageProps.page, pageNumbers: { start: 3 } } },
      headers: { default: header }, children: [...info, ...body, ...registration] },
  ],
});

Packer.toBuffer(doc).then((buf) => fs.writeFileSync(out, buf));
