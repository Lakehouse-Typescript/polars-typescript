import {
  type Table,
  type Column,
  type Value,
  type Names,
  type Closed,
  checkInt,
  uniqueNames,
  names,
  List,
  InvalidOperationError,
  ComputeError,
  isTemporal,
  isNumeric,
} from "../core/types.js";
import {
  table,
  groups,
  schemaOf,
  column,
  getColumns,
  take,
} from "../core/table.js";
import { type Inputs, context, expand, materialize } from "../expr/kernel.js";
import { duration } from "../expr/namespaces.js";
export interface DynamicOptions {
  every: number | string;
  period?: number | string;
  offset?: number | string;
  groupBy?: Names;
  closed?: Closed;
  label?: "left" | "right" | "datapoint";
  includeBoundaries?: boolean;
  startBy?: "window" | "datapoint";
}
export type GroupSpec =
  { keys: readonly Inputs[] } | { index: string; options: DynamicOptions };
interface Grouped {
  keys: Table;
  rows: number[][];
}
function byKeys(data: Table, inputs: readonly Inputs[]): Grouped {
  const ctx = context(data);
  const ks = expand(inputs, schemaOf(data));
  if (!ks.length)
    throw new InvalidOperationError("Expected at least one group key");
  const keys = table(
    ks.map(
      (k) =>
        [
          k.name,
          { dtype: k.dtype, values: materialize(k, ctx, data.height) },
        ] as const,
    ),
  );
  const rows = [
    ...groups(
      [...keys.columns.values()].map((c) => c.values),
      data.height,
    ).values(),
  ];
  return {
    keys: take(
      keys,
      rows.map((r) => r[0]),
    ),
    rows,
  };
}
function interval(value: number | string, temporal: boolean) {
  if (typeof value === "number")
    return checkInt(value, "interval", Number.MIN_SAFE_INTEGER);
  if (temporal) return duration(value);
  if (!/^-?\d+i$/.test(value))
    throw new InvalidOperationError("Expected an integer interval such as 5i");
  return checkInt(
    Number(value.slice(0, -1)),
    "interval",
    Number.MIN_SAFE_INTEGER,
  );
}
function byTime(data: Table, index: string, opts: DynamicOptions): Grouped {
  const by = names(opts.groupBy ?? []);
  const { values, dtype } = column(data, index);
  const temporal = isTemporal(dtype);
  if (!temporal && !isNumeric(dtype))
    throw new InvalidOperationError("Expected a temporal or numeric index");
  const every = interval(opts.every, temporal),
    period = interval(opts.period ?? opts.every, temporal),
    offset =
      interval(opts.offset ?? 0, temporal) +
      (temporal && typeof opts.every === "string" && opts.every.endsWith("w")
        ? -3 * 86400000
        : 0);
  if (every <= 0 || period <= 0)
    throw new RangeError("every and period must be positive");
  const closed = opts.closed ?? "left",
    left = closed === "left" || closed === "both",
    right = closed === "right" || closed === "both";
  const rows: number[][] = [],
    labels: Value[] = [],
    low: Value[] = [],
    high: Value[] = [];
  const convert = (n: number) =>
    temporal
      ? new Date(n)
      : dtype === "Int64" || dtype === "UInt64"
        ? BigInt(n)
        : n;
  for (const partition of groups(getColumns(data, by), data.height).values()) {
    const v = partition.map((i) => {
      if (values[i] === null || !Number.isSafeInteger(Number(values[i])))
        throw new ComputeError(
          "Dynamic index requires non-null, safe integer values or dates",
        );
      return Number(values[i]);
    });
    if (v.some((x, i) => i && x < v[i - 1]))
      throw new ComputeError("Dynamic index must be sorted within each group");
    let start =
      opts.startBy === "datapoint"
        ? v[0]
        : Math.floor((v[0] - offset) / every) * every + offset;
    if (!left && start === v[0] && opts.startBy !== "datapoint") start -= every;
    let a = 0,
      b = 0;
    while (a < v.length) {
      const end = start + period;
      if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end))
        throw new ComputeError("Dynamic boundary exceeds safe integer range");
      while (a < v.length && (v[a] < start || (!left && v[a] === start))) a++;
      if (a === v.length) break;
      b = Math.max(a, b);
      while (b < v.length && (v[b] < end || (right && v[b] === end))) b++;
      if (a < b) {
        rows.push(partition.slice(a, b));
        low.push(convert(start));
        high.push(convert(end));
        labels.push(
          opts.label === "datapoint"
            ? values[partition[a]]
            : convert(opts.label === "right" ? end : start),
        );
      }
      start += Math.max(1, Math.floor((v[a] - end) / every)) * every;
    }
  }
  const entries: [string, Column][] = [
    ...take(
      table(
        by.map((k) => [k, column(data, k)] as const),
        data.height,
      ),
      rows.map((r) => r[0]),
    ).columns,
  ];
  if (opts.includeBoundaries)
    entries.push(
      ["_lower_boundary", { values: low, dtype }],
      ["_upper_boundary", { values: high, dtype }],
    );
  entries.push([index, { values: labels, dtype }]);
  return { keys: table(entries), rows };
}
function grouped(data: Table, spec: GroupSpec) {
  return "keys" in spec
    ? byKeys(data, spec.keys)
    : byTime(data, spec.index, spec.options);
}
export function aggregateGroups(
  data: Table,
  spec: GroupSpec,
  inputs: readonly Inputs[],
): Table {
  const { keys, rows } = grouped(data, spec);
  const ks = expand(inputs, schemaOf(data), new Set(keys.columns.keys()));
  uniqueNames([...keys.columns.keys(), ...ks.map((k) => k.name)]);
  const values = ks.map(() => new Array<Value>(rows.length));
  for (let i = 0; i < rows.length; i++) {
    const ctx = context(data, rows[i]);
    for (let j = 0; j < ks.length; j++) {
      const result = ks[j].run(ctx);
      values[j][i] = ks[j].scalar ? result[0] : result;
    }
  }
  return table(
    [
      ...keys.columns,
      ...ks.map(
        (k, i) =>
          [
            k.name,
            { dtype: k.scalar ? k.dtype : List(k.dtype), values: values[i] },
          ] as const,
      ),
    ],
    rows.length,
  );
}
export function groupSlice(
  data: Table,
  spec: GroupSpec,
  n: number,
  last: boolean,
) {
  checkInt(n, "n");
  return take(
    data,
    grouped(data, spec).rows.flatMap((rows) =>
      last ? rows.slice(Math.max(0, rows.length - n)) : rows.slice(0, n),
    ),
  );
}
