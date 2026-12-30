import {
  type Table,
  type Names,
  type Value,
  type Column,
  type DataType,
  type Row,
  names,
  common,
  uniqueNames,
  InvalidOperationError,
  ShapeError,
  ComputeError,
} from "../core/types.js";
import { cast, key } from "../core/values.js";
import {
  table,
  column,
  getColumns,
  groups,
  indices,
  take,
} from "../core/table.js";
import { type Aggregate, aggregate, outputType } from "../expr/stats.js";
export interface PivotOptions {
  on: string;
  index: Names;
  values: string;
  aggregateFunction?: Extract<
    Aggregate,
    | "min"
    | "max"
    | "sum"
    | "mean"
    | "median"
    | "first"
    | "last"
    | "len"
    | "count"
  >;
  sortColumns?: boolean;
}
export interface UnpivotOptions {
  on?: Names;
  index?: Names;
  variableName?: string;
  valueName?: string;
}
export interface ExplodeOptions {
  emptyAsNull?: boolean;
  keepNulls?: boolean;
}
export function explode(
  data: Table,
  fields: Names,
  options: ExplodeOptions = {},
): Table {
  const keys = names(fields);
  uniqueNames(keys);
  if (!keys.length)
    throw new InvalidOperationError("Choose list columns to explode");
  const lists = keys.map((k) => {
    const col = column(data, k);
    if (typeof col.dtype !== "object" || col.dtype.kind !== "List")
      throw new InvalidOperationError(`Expected list column "${k}"`);
    return {
      name: k,
      dtype: col.dtype.inner,
      values: col.values,
      out: [] as Value[],
    };
  });
  const rows: number[] = [];
  for (let i = 0; i < data.height; i++) {
    let n: number | undefined;
    for (const list of lists) {
      const v = list.values[i] as Value[] | null;
      const items =
        v === null
          ? options.keepNulls === false
            ? []
            : [null]
          : v.length || !options.emptyAsNull
            ? v
            : [null];
      n ??= items.length;
      if (items.length !== n)
        throw new ShapeError("Exploded lists must have matching lengths");
      for (const x of items) list.out.push(x);
    }
    for (let j = 0; j < n!; j++) rows.push(i);
  }
  const result = new Map(take(data, rows).columns);
  for (const list of lists)
    result.set(list.name, { dtype: list.dtype, values: list.out });
  return table(result, rows.length);
}
export function unnest(data: Table, fields: Names): Table {
  const keys = names(fields);
  getColumns(data, keys);
  const out: [string, Column][] = [];
  for (const [name, col] of data.columns) {
    if (!keys.includes(name)) {
      out.push([name, col]);
      continue;
    }
    if (typeof col.dtype !== "object" || col.dtype.kind !== "Struct")
      throw new InvalidOperationError("Expected a struct");
    for (const [field, dtype] of Object.entries(col.dtype.fields)) {
      out.push([
        field,
        {
          dtype,
          values: col.values.map((v) =>
            v === null ? null : (v as Row)[field],
          ),
        },
      ]);
    }
  }
  return table(out, data.height);
}
export function unpivot(data: Table, opts: UnpivotOptions = {}): Table {
  const index = names(opts.index ?? []);
  const fields = names(
    opts.on ?? [...data.columns.keys()].filter((k) => !index.includes(k)),
  );
  uniqueNames([...index, ...fields]);
  const dtype = fields.reduce<DataType>(
    (t, k) => common(t, column(data, k).dtype),
    "Null",
  );
  const ids = indices(data.height);
  const keys = table(
    index.map((k) => [k, column(data, k)] as const),
    data.height,
  );
  const columns = take(
    keys,
    fields.flatMap(() => ids),
  ).columns;
  const variables = fields.flatMap((k) => Array(data.height).fill(k));
  const values = fields.flatMap((k) =>
    column(data, k).values.map((x) => cast(x, dtype)),
  );
  return table([
    ...columns,
    [opts.variableName ?? "variable", { dtype: "String", values: variables }],
    [opts.valueName ?? "value", { dtype, values }],
  ]);
}
export function pivot(data: Table, opts: PivotOptions): Table {
  const index = names(opts.index),
    on = column(data, opts.on),
    value = column(data, opts.values);
  const partitions = [...groups(getColumns(data, index), data.height).values()];
  const keys = table(
    index.map((k) => [k, column(data, k)] as const),
    data.height,
  );
  const columns: [string, Column][] = [
    ...take(
      keys,
      partitions.map((v) => v[0]),
    ).columns,
  ];
  const options = new Map<string, string>();
  for (const x of on.values)
    options.set(key(x), x === null ? "null" : String(cast(x, "String")));
  const labels = [...options.entries()];
  if (opts.sortColumns)
    labels.sort((a, b) => (a[1] < b[1] ? -1 : a[1] > b[1] ? 1 : 0));
  const op = opts.aggregateFunction;
  const dtype = op ? outputType(op, value.dtype) : value.dtype;
  const values = labels.map(() => new Array<Value>(partitions.length));
  partitions.forEach((rows, i) => {
    const groups = new Map<string, Value[]>();
    for (const row of rows) {
      const id = key(on.values[row]);
      const items = groups.get(id) ?? [];
      items.push(value.values[row]);
      groups.set(id, items);
    }
    labels.forEach(([id], j) => {
      const items = groups.get(id) ?? [];
      if (!op && items.length > 1)
        throw new ComputeError(
          "Multiple values in a pivot cell require an aggregateFunction",
        );
      values[j][i] = op
        ? aggregate(items, value.dtype, op)
        : (items[0] ?? null);
    });
  });
  labels.forEach(([, name], i) =>
    columns.push([name, { dtype, values: values[i] }]),
  );
  return table(columns, partitions.length);
}
