import {
  type DataType,
  type Row,
  type Names,
  SchemaError,
  ShapeError,
  ComputeError,
  InvalidOperationError,
  names,
  uniqueNames,
  checkInt,
} from "../core/types.js";
import { cast, parseDate } from "../core/values.js";
import { table } from "../core/table.js";
import { DataFrame, frame, type FrameOptions } from "../frame/frame.js";
export type TextInput = string | Uint8Array;
export interface CsvReadOptions extends FrameOptions {
  separator?: string;
  quoteChar?: string;
  hasHeader?: boolean;
  newColumns?: readonly string[];
  columns?: Names;
  nullValues?: string | readonly string[];
  tryParseDates?: boolean;
  skipRows?: number;
  nRows?: number;
  inferSchemaLength?: number | null;
  missingUtf8IsEmptyString?: boolean;
}
export interface CsvWriteOptions {
  separator?: string;
  quoteChar?: string;
  includeHeader?: boolean;
  includeBom?: boolean;
  lineTerminator?: string;
  nullValue?: string;
}
export function decode(input: TextInput): string {
  return (
    typeof input === "string"
      ? input
      : new TextDecoder("utf-8", { fatal: true }).decode(input)
  ).replace(/^\uFEFF/, "");
}
function delimiters(opts: CsvReadOptions | CsvWriteOptions) {
  const sep = opts.separator ?? ",",
    quote = opts.quoteChar ?? '"';
  if (
    sep.length !== 1 ||
    quote.length !== 1 ||
    sep === quote ||
    /[\r\n]/.test(sep + quote)
  )
    throw new InvalidOperationError(
      "Choose distinct single-character separator and quoteChar",
    );
  return { sep, quote };
}
export function* csvRows(
  text: string,
  opts: CsvReadOptions = {},
): Generator<(string | null)[]> {
  const { sep, quote } = delimiters(opts);
  const nulls = new Set(
    typeof opts.nullValues === "string"
      ? [opts.nullValues]
      : (opts.nullValues ?? []),
  );
  let pos = 0,
    line = 0;
  while (pos < text.length) {
    const row: (string | null)[] = [];
    line++;
    for (;;) {
      const quoted = text[pos] === quote;
      let value = "";
      if (quoted) {
        pos++;
        for (;;) {
          const end = text.indexOf(quote, pos);
          if (end < 0)
            throw new ComputeError(`Unclosed quote in CSV record ${line}`);
          value += text.slice(pos, end);
          pos = end + 1;
          if (text[pos] !== quote) break;
          pos++;
          value += quote;
        }
        if (
          pos < text.length &&
          text[pos] !== sep &&
          text[pos] !== "\r" &&
          text[pos] !== "\n"
        )
          throw new ComputeError(
            `Unexpected text after quote in CSV record ${line}`,
          );
      } else {
        const start = pos;
        while (
          pos < text.length &&
          text[pos] !== sep &&
          text[pos] !== "\r" &&
          text[pos] !== "\n"
        ) {
          if (text[pos] === quote)
            throw new ComputeError(`Unexpected quote in CSV record ${line}`);
          pos++;
        }
        value = text.slice(start, pos);
      }
      row.push(
        line === 1 && opts.hasHeader !== false && !opts.skipRows
          ? value
          : (!quoted && value === "" && !opts.missingUtf8IsEmptyString) ||
              nulls.has(value)
            ? null
            : value,
      );
      if (text[pos] !== sep) break;
      pos++;
    }
    if (text[pos] === "\r") pos++;
    if (text[pos] === "\n") pos++;
    yield row;
  }
}
function inferCsv(
  values: readonly (string | null)[],
  dates: boolean,
): DataType {
  const items = values.filter((x) => x !== null);
  if (items.length === 0) return "String";
  if (items.every((x) => /^(?:true|false)$/i.test(x))) return "Boolean";
  if (items.every((x) => /^[+-]?\d+$/.test(x))) {
    if (items.every((x) => Number(x) >= -2147483648 && Number(x) <= 2147483647))
      return "Int32";
    if (items.every((x) => BigInt.asIntN(64, BigInt(x)) === BigInt(x)))
      return "Int64";
    if (items.every((x) => BigInt.asUintN(64, BigInt(x)) === BigInt(x)))
      return "UInt64";
    return "String";
  }
  if (items.every((x) => cast(x, "Float64", false) !== null)) return "Float64";
  if (
    dates &&
    items.every((x) => {
      try {
        parseDate(x);
        return true;
      } catch {
        return false;
      }
    })
  )
    return items.every((x) => x.length === 10) ? "Date" : "Datetime";
  return "String";
}
export function readCsv(
  input: TextInput,
  opts: CsvReadOptions = {},
): DataFrame {
  const rows = csvRows(decode(input), opts);
  const skip = checkInt(opts.skipRows ?? 0, "skipRows");
  for (let i = 0; i < skip; i++) rows.next();
  const first = rows.next().value as (string | null)[] | undefined;
  if (!first) {
    if (opts.schema) return new DataFrame({}, opts);
    throw new ComputeError("CSV input is empty");
  }
  const max =
    opts.nRows === undefined ? Infinity : checkInt(opts.nRows, "nRows");
  const limit =
    opts.inferSchemaLength == null
      ? Infinity
      : checkInt(opts.inferSchemaLength, "inferSchemaLength");
  const labels = first.map(
    (x, i) =>
      opts.newColumns?.[i] ??
      (opts.hasHeader === false ? "column_" + (i + 1) : (x ?? "")),
  );
  if ((opts.newColumns?.length ?? 0) > labels.length)
    throw new ShapeError("Too many new column names");
  uniqueNames(labels);
  for (const k of Object.keys(opts.schema ?? {}))
    if (!labels.includes(k))
      throw new SchemaError(`CSV field "${k}" not found`);
  const fields = opts.columns === undefined ? labels : names(opts.columns);
  uniqueNames(fields);
  const selected = fields.map((name) => {
    const index = labels.indexOf(name);
    if (index < 0) throw new SchemaError(`CSV field "${name}" not found`);
    return { index, name, values: [] as (string | null)[] };
  });
  let count = 0;
  function add(row: (string | null)[]) {
    if (row.length !== labels.length)
      throw new ShapeError(
        `Expected ${labels.length} fields in CSV row ${count + 1}, received ${row.length}`,
      );
    for (const { index, values } of selected) values.push(row[index]);
    count++;
  }
  if (opts.hasHeader === false && max > 0) add(first);
  while (count < max) {
    const next = rows.next();
    if (next.done) break;
    add(next.value);
  }
  return frame(
    table(
      selected.map(({ name, values }) => {
        const dtype =
          opts.schema && Object.hasOwn(opts.schema, name)
            ? opts.schema[name]
            : inferCsv(values.slice(0, limit), !!opts.tryParseDates);
        return [
          name,
          { dtype, values: values.map((x) => cast(x, dtype, opts.strict)) },
        ] as const;
      }),
      count,
    ),
  );
}
export function writeCsv(df: DataFrame, opts: CsvWriteOptions = {}): string {
  const { sep, quote } = delimiters(opts),
    end = opts.lineTerminator ?? "\n";
  const escape = (text: string) =>
    text === "" ||
    text.includes(sep) ||
    text.includes(quote) ||
    /[\r\n]/.test(text)
      ? quote + text.replaceAll(quote, quote + quote) + quote
      : text;
  const names = df.columns,
    types = df.dtypes;
  const lines: string[] = [];
  if (opts.includeHeader !== false && names.length)
    lines.push(names.map(escape).join(sep));
  for (const row of df) {
    lines.push(
      names
        .map((name, i) => {
          const x = row[name];
          if (x === null)
            return opts.nullValue === undefined
              ? ""
              : opts.nullValue === ""
                ? ""
                : escape(opts.nullValue);
          if (x instanceof Date)
            return types[i] === "Date"
              ? x.toISOString().slice(0, 10)
              : x.toISOString();
          if (typeof x === "object")
            throw new InvalidOperationError(
              "CSV expects scalar columns. Use JSON for nested data",
            );
          return escape(String(x));
        })
        .join(sep),
    );
  }
  return (
    (opts.includeBom ? "\uFEFF" : "") +
    (lines.length ? lines.join(end) + end : "")
  );
}
function parseJson(text: string): unknown {
  return JSON.parse(
    text,
    (_key: string, value: unknown, context?: { source?: string }) => {
      if (
        typeof value === "number" &&
        Number.isInteger(value) &&
        !Number.isSafeInteger(value)
      ) {
        if (!context?.source)
          throw new ComputeError(
            "Use a decimal string for an exact 64-bit integer in this runtime",
          );
        if (/^-?\d+$/.test(context.source)) return BigInt(context.source);
      }
      return value;
    },
  );
}
function json(value: unknown) {
  return JSON.stringify(value, (_, v: unknown) =>
    typeof v === "bigint"
      ? v.toString()
      : v instanceof Uint8Array
        ? Array.from(v)
        : v,
  );
}
export function writeNdjson(df: DataFrame) {
  return df.height ? Array.from(df, json).join("\n") + "\n" : "";
}
export function writeJson(df: DataFrame) {
  return json(df.toRecords());
}
export function readJson(input: TextInput, opts: FrameOptions = {}) {
  const parsed: unknown = parseJson(decode(input));
  if (!Array.isArray(parsed))
    throw new ShapeError("JSON input must be an array of records");
  return new DataFrame(parsed, opts);
}
export function parseRecord(text: string, line: number): Row {
  try {
    const row = parseJson(text);
    if (!row || typeof row !== "object" || Array.isArray(row))
      throw new ShapeError("Expected an object");
    return row as Row;
  } catch (error) {
    throw new ComputeError(`Invalid NDJSON at line ${line}`, { cause: error });
  }
}
export function readNdjson(input: TextInput, opts: FrameOptions = {}) {
  const rows: Row[] = [];
  let line = 0;
  for (const text of decode(input).split(/\r?\n/)) {
    line++;
    if (!text.trim()) continue;
    rows.push(parseRecord(text, line));
  }
  return new DataFrame(rows, opts);
}
