import {
  type Table,
  type Names,
  type Value,
  type Column,
  type DataType,
  type Schema,
  SchemaError,
  ShapeError,
  InvalidOperationError,
  names,
  checkInt,
  common,
  sameType,
} from "../core/types.js";
import { cast, order } from "../core/values.js";
import {
  column,
  getColumns,
  groups,
  indices,
  project,
  schemaOf,
  table,
  take,
} from "../core/table.js";
import {
  type IntoExpr,
  type Inputs,
  type Kernel,
  expand,
  context,
  expectType,
  materialize,
} from "../expr/kernel.js";
export interface FrameSortOptions {
  descending?: boolean | readonly boolean[];
  nullsLast?: boolean | readonly boolean[];
}
export interface UniqueOptions {
  subset?: Names;
  keep?: "first" | "last" | "any" | "none";
}
export interface ConcatOptions {
  how?:
    | "vertical"
    | "verticalRelaxed"
    | "horizontal"
    | "diagonal"
    | "diagonalRelaxed";
}
export function filter(data: Table, preds: readonly Kernel[]): Table {
  if (!preds.length)
    throw new InvalidOperationError("Expected a filter predicate");
  const ctx = context(data);
  const mask = preds.map((p) => {
    expectType(p.dtype, ["Boolean"], "filter");
    return materialize(p, ctx, data.height);
  });
  const rows: number[] = [];
  for (let i = 0; i < data.height; i++)
    if (mask.every((v) => v[i] === true)) rows.push(i);
  return take(data, rows);
}
export function filterBy(data: Table, inputs: readonly Inputs[]) {
  return filter(data, expand(inputs, schemaOf(data)));
}
export function sort(
  data: Table,
  by: IntoExpr | readonly IntoExpr[],
  options: FrameSortOptions = {},
): Table {
  const ctx = context(data);
  const keys = expand([by], schemaOf(data)).map((k) =>
    materialize(k, ctx, data.height),
  );
  if (!keys.length)
    throw new InvalidOperationError("Expected at least one sort key");
  const flags = (
    value: boolean | readonly boolean[] | undefined,
  ): readonly boolean[] => {
    if (Array.isArray(value)) {
      if (value.length !== keys.length)
        throw new ShapeError("Sort options must match key count");
      return value;
    }
    return Array(keys.length).fill(value ?? false);
  };
  const desc = flags(options.descending),
    nulls = flags(options.nullsLast);
  const rows = indices(data.height).sort((a, b) => {
    for (let i = 0; i < keys.length; i++) {
      const delta = order(keys[i][a], keys[i][b], desc[i], nulls[i]);
      if (delta) return delta;
    }
    return 0;
  });
  return take(data, rows);
}
export function unique(data: Table, opts: UniqueOptions = {}) {
  const keys = getColumns(data, names(opts.subset ?? [...data.columns.keys()]));
  const selected: number[] = [];
  for (const group of groups(keys, data.height).values()) {
    if (opts.keep === "none" && group.length > 1) continue;
    selected.push(opts.keep === "last" ? group[group.length - 1] : group[0]);
  }
  return take(
    data,
    selected.sort((a, b) => a - b),
  );
}
export function dropMissing(
  data: Table,
  subset: Names | undefined,
  nan = false,
) {
  const cols = getColumns(data, names(subset ?? [...data.columns.keys()]));
  return take(
    data,
    indices(data.height).filter((i) =>
      cols.every((v) => (nan ? !Number.isNaN(v[i]) : v[i] !== null)),
    ),
  );
}
export function rename(data: Table, mapping: Readonly<Record<string, string>>) {
  for (const k of Object.keys(mapping)) column(data, k);
  return table(
    [...data.columns].map(
      ([k, c]) => [Object.hasOwn(mapping, k) ? mapping[k] : k, c] as const,
    ),
    data.height,
  );
}
export function drop(data: Table, keys: Names[]) {
  const removed = new Set(keys.flatMap(names));
  for (const k of removed) column(data, k);
  return project(
    data,
    [...data.columns.keys()].filter((k) => !removed.has(k)),
  );
}
export function withIndex(data: Table, name = "index", offset = 0): Table {
  checkInt(offset, "offset");
  if (offset + data.height > 4294967296)
    throw new RangeError("Row index exceeds UInt32");
  return table([
    [
      name,
      {
        dtype: "UInt32",
        values: Array.from({ length: data.height }, (_, i) => offset + i),
      },
    ],
    ...data.columns,
  ]);
}
function stackedType(columns: readonly Column[], relaxed: boolean): DataType {
  let dtype = columns[0].dtype;
  for (const col of columns) {
    if (relaxed) dtype = common(dtype, col.dtype);
    else if (!sameType(dtype, col.dtype))
      throw new SchemaError("Mismatched dtypes for vertical concatenation");
  }
  return dtype;
}
export function concatenate(
  tables: readonly Table[],
  { how = "vertical" }: ConcatOptions = {},
): Table {
  if (!tables.length)
    throw new InvalidOperationError("Expected at least one DataFrame");
  if (how === "horizontal") {
    const height = tables.reduce((h, t) => Math.max(h, t.height), 0);
    const entries = tables.flatMap((data) =>
      [...data.columns].map(
        ([k, c]) =>
          [
            k,
            {
              dtype: c.dtype,
              values: c.values.concat(Array(height - data.height).fill(null)),
            },
          ] as const,
      ),
    );
    return table(entries, height);
  }
  const fields = [...tables[0].columns.keys()];
  if (how === "diagonal" || how === "diagonalRelaxed") {
    const seen = new Set(fields);
    for (const data of tables)
      for (const k of data.columns.keys())
        if (!seen.has(k)) {
          seen.add(k);
          fields.push(k);
        }
  } else if (
    tables.some(
      (data) =>
        data.columns.size !== fields.length ||
        [...data.columns.keys()].some((k, i) => k !== fields[i]),
    )
  )
    throw new SchemaError(
      "Column names and order must match for vertical concatenation",
    );
  const columns = new Map<string, Column>();
  for (const k of fields) {
    const present = tables.flatMap((data) =>
      data.columns.has(k) ? [column(data, k)] : [],
    );
    const dtype = stackedType(present, how.endsWith("Relaxed"));
    const values: Value[] = [];
    for (const data of tables) {
      const col = data.columns.get(k);
      if (!col) for (let i = 0; i < data.height; i++) values.push(null);
      else if (sameType(col.dtype, dtype))
        for (const x of col.values) values.push(x);
      else for (const x of col.values) values.push(cast(x, dtype));
    }
    columns.set(k, { dtype, values });
  }
  return table(
    columns,
    tables.reduce((h, t) => h + t.height, 0),
  );
}
export function matchSchema(data: Table, schema: Schema, strict = true): Table {
  for (const k of Object.keys(schema)) column(data, k);
  const out = new Map(data.columns);
  for (const [k, t] of Object.entries(schema))
    out.set(k, {
      dtype: t,
      values: column(data, k).values.map((x) => cast(x, t, strict)),
    });
  return table(out, data.height);
}
