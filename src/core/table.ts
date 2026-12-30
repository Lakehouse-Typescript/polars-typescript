import {
  type Table,
  type Column,
  type Schema,
  type Row,
  type Value,
  type Columns,
  ColumnNotFoundError,
  DuplicateError,
  ShapeError,
  checkInt,
  uniqueNames,
} from "./types.js";
import { copy, key, makeColumn } from "./values.js";
export function table(
  entries: Iterable<readonly [string, Column]>,
  height?: number,
): Table {
  const columns = new Map<string, Column>();
  for (const [name, col] of entries) {
    if (columns.has(name))
      throw new DuplicateError(`Duplicate column "${name}"`);
    height ??= col.values.length;
    if (col.values.length !== height)
      throw new ShapeError(
        `Column "${name}" has length ${col.values.length}, expected ${height}`,
      );
    columns.set(name, col);
  }
  return { columns, height: height ?? 0 };
}
export function fromInput(
  input: Columns | readonly Readonly<Row>[],
  schema: Schema = {},
  strict = true,
): Table {
  const entries = new Map<string, Column>();
  if (Array.isArray(input)) {
    const fields = new Set(Object.keys(schema));
    for (const row of input) {
      if (!row || typeof row !== "object" || Array.isArray(row))
        throw new ShapeError("Expected records");
      for (const name of Object.keys(row)) fields.add(name);
    }
    for (const name of fields)
      entries.set(
        name,
        makeColumn(
          input.map((row) => (Object.hasOwn(row, name) ? row[name] : null)),
          Object.hasOwn(schema, name) ? schema[name] : undefined,
          strict,
        ),
      );
    return table(entries, input.length);
  }
  for (const [name, values] of Object.entries(input as Columns)) {
    entries.set(
      name,
      makeColumn(
        values,
        Object.hasOwn(schema, name) ? schema[name] : undefined,
        strict,
      ),
    );
  }
  const height = entries.values().next().value?.values.length ?? 0;
  for (const [name, t] of Object.entries(schema))
    if (!entries.has(name))
      entries.set(name, makeColumn(Array(height).fill(null), t));
  return table(entries);
}
export function column(data: Table, name: string): Column {
  const result = data.columns.get(name);
  if (!result)
    throw new ColumnNotFoundError(
      `Column "${name}" not found. Available columns: ${[...data.columns.keys()].join(", ")}`,
    );
  return result;
}
export function schemaOf(data: Table): Schema {
  return Object.fromEntries([...data.columns].map(([k, v]) => [k, v.dtype]));
}
export function rowAt(data: Table, i: number): Row {
  return Object.fromEntries(
    Array.from(data.columns, ([name, col]) => [name, copy(col.values[i])]),
  );
}
export function indexAt(index: number, length: number) {
  const n = index < 0 ? length + index : index;
  if (!Number.isSafeInteger(n) || n < 0 || n >= length)
    throw new RangeError(`Index ${index} outside length ${length}`);
  return n;
}
export function indices(n: number): number[] {
  return Array.from({ length: n }, (_, i) => i);
}
export function take(data: Table, rows: readonly number[]): Table {
  return table(
    Array.from(
      data.columns,
      ([k, c]) =>
        [k, { dtype: c.dtype, values: rows.map((i) => c.values[i]) }] as const,
    ),
    rows.length,
  );
}
export function slice(data: Table, offset: number, length?: number): Table {
  checkInt(offset, "offset", Number.MIN_SAFE_INTEGER);
  const start =
    offset < 0
      ? Math.max(0, data.height + offset)
      : Math.min(offset, data.height);
  const end =
    length === undefined
      ? data.height
      : Math.min(data.height, start + checkInt(length, "length"));
  return table(
    Array.from(
      data.columns,
      ([k, c]) =>
        [k, { dtype: c.dtype, values: c.values.slice(start, end) }] as const,
    ),
    end - start,
  );
}
export function project(data: Table, fields: readonly string[]): Table {
  return table(
    fields.map((k) => [k, column(data, k)] as const),
    data.height,
  );
}
export function groups(
  keys: readonly (readonly Value[])[],
  height: number,
  skipNull = false,
): Map<string, number[]> {
  const out = new Map<string, number[]>();
  for (let i = 0; i < height; i++) {
    const values = keys.map((v) => v[i]);
    if (skipNull && values.includes(null)) continue;
    const id = key(values);
    const group = out.get(id);
    if (group) group.push(i);
    else out.set(id, [i]);
  }
  return out;
}
export function getColumns(data: Table, keys: readonly string[]) {
  uniqueNames(keys);
  return keys.map((k) => column(data, k).values);
}
