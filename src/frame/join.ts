import {
  type Table,
  type Column,
  type Names,
  type Value,
  type DataType,
  names,
  uniqueNames,
  ComputeError,
  SchemaError,
  InvalidOperationError,
  ShapeError,
  sameType,
  isNumeric,
  isTemporal,
} from "../core/types.js";
import {
  column,
  groups,
  getColumns,
  table,
  take,
  indices,
} from "../core/table.js";
import { key, compare } from "../core/values.js";
import { duration } from "../expr/namespaces.js";
export type JoinHow =
  "inner" | "left" | "right" | "full" | "semi" | "anti" | "cross";
export interface JoinOptions {
  on?: Names;
  leftOn?: Names;
  rightOn?: Names;
  how?: JoinHow;
  nullsEqual?: boolean;
  suffix?: string;
  validate?: "m:m" | "1:m" | "m:1" | "1:1";
  coalesce?: boolean;
}
export interface AsOfOptions {
  on?: string;
  leftOn?: string;
  rightOn?: string;
  by?: Names;
  byLeft?: Names;
  byRight?: Names;
  strategy?: "backward" | "forward" | "nearest";
  allowExactMatches?: boolean;
  tolerance?: number | bigint | string;
  checkSortedness?: boolean;
  suffix?: string;
  coalesce?: boolean;
}
interface Pairs {
  left: number[];
  right: number[];
}
function keys(opts: JoinOptions): [string[], string[]] {
  if (opts.how === "cross") {
    if (
      opts.on !== undefined ||
      opts.leftOn !== undefined ||
      opts.rightOn !== undefined
    )
      throw new InvalidOperationError("Cross joins use all row pairs");
    return [[], []];
  }
  if (
    opts.on !== undefined &&
    (opts.leftOn !== undefined || opts.rightOn !== undefined)
  )
    throw new InvalidOperationError("Choose on or leftOn and rightOn");
  const l = names(opts.on ?? opts.leftOn ?? []),
    r = names(opts.on ?? opts.rightOn ?? []);
  if (!l.length || l.length !== r.length)
    throw new ShapeError(
      "Join keys must be non-empty and have matching lengths",
    );
  return [l, r];
}
function checkKeys(a: Table, b: Table, l: string[], r: string[]) {
  uniqueNames(l);
  uniqueNames(r);
  if (l.length !== r.length) throw new ShapeError("Key widths must agree");
  for (let i = 0; i < l.length; i++) {
    const x = column(a, l[i]),
      y = column(b, r[i]);
    if (!sameType(x.dtype, y.dtype) && x.dtype !== "Null" && y.dtype !== "Null")
      throw new SchemaError(
        `Join key types differ for "${l[i]}" and "${r[i]}"`,
      );
  }
}
function assemble(
  a: Table,
  b: Table,
  l: string[],
  r: string[],
  pairs: Pairs,
  opts: JoinOptions,
) {
  const { left, right } = pairs;
  const entries: [string, Column][] = [];
  const coalesce = opts.coalesce ?? opts.how !== "full";
  const keepRight = opts.how === "right";
  const leftNames = new Set<string>();
  for (const [name, c] of a.columns) {
    const i = l.indexOf(name);
    if (coalesce && keepRight && i !== -1) continue;
    const other = coalesce && i !== -1 ? column(b, r[i]) : undefined;
    const dtype = c.dtype === "Null" && other ? other.dtype : c.dtype;
    entries.push([
      name,
      {
        dtype,
        values: left.map((row, j) =>
          row < 0 ? (other?.values[right[j]] ?? null) : c.values[row],
        ),
      },
    ]);
    leftNames.add(name);
  }
  for (const [name, c] of b.columns) {
    if (coalesce && !keepRight && r.includes(name)) continue;
    const output = leftNames.has(name)
      ? name + (opts.suffix ?? "_right")
      : name;
    entries.push([
      output,
      {
        dtype: c.dtype,
        values: right.map((row) => (row < 0 ? null : c.values[row])),
      },
    ]);
  }
  return table(entries, left.length);
}
function validate(index: Map<string, number[]>, side: string) {
  for (const rows of index.values())
    if (rows.length > 1)
      throw new ComputeError(
        `Join validation failed: ${side} keys must be unique`,
      );
}
export function join(a: Table, b: Table, opts: JoinOptions): Table {
  const how = opts.how ?? "inner";
  if (
    !["inner", "left", "right", "full", "semi", "anti", "cross"].includes(how)
  )
    throw new InvalidOperationError(`Unsupported join strategy ${how}`);
  const [l, r] = keys(opts);
  checkKeys(a, b, l, r);
  const lc = getColumns(a, l),
    rc = getColumns(b, r);
  const skip = opts.nullsEqual !== true;
  const pairs: Pairs = { left: [], right: [] };
  const swapped = how === "right";
  const lookup = groups(swapped ? lc : rc, swapped ? a.height : b.height, skip);
  const validation = opts.validate ?? "m:m";
  if (!["m:m", "1:m", "m:1", "1:1"].includes(validation))
    throw new InvalidOperationError("Invalid join validation");
  if (validation.startsWith("1"))
    validate(swapped ? lookup : groups(lc, a.height, skip), "left");
  if (validation.endsWith("1"))
    validate(swapped ? groups(rc, b.height, skip) : lookup, "right");
  const seen = how === "full" ? new Uint8Array(b.height) : undefined;
  const probe = swapped ? rc : lc;
  const left = swapped ? pairs.right : pairs.left,
    right = swapped ? pairs.left : pairs.right;
  for (let i = 0; i < (swapped ? b.height : a.height); i++) {
    const values = probe.map((v) => v[i]);
    const found =
      skip && values.includes(null) ? undefined : lookup.get(key(values));
    if (how === "semi" || how === "anti") {
      if (!!found === (how === "semi")) left.push(i);
    } else if (found) {
      for (const j of found) {
        left.push(i);
        right.push(j);
        if (seen) seen[j] = 1;
      }
    } else if (how === "left" || how === "right" || how === "full") {
      left.push(i);
      right.push(-1);
    }
  }
  if (how === "semi" || how === "anti") return take(a, left);
  if (seen)
    for (let i = 0; i < seen.length; i++)
      if (!seen[i]) {
        left.push(-1);
        right.push(i);
      }
  return assemble(a, b, l, r, pairs, opts);
}
function distance(x: Value, y: Value): number | bigint {
  if (typeof x === "bigint" && typeof y === "bigint")
    return x > y ? x - y : y - x;
  return Math.abs(Number(x) - Number(y));
}
function tolerance(value: AsOfOptions["tolerance"], t: DataType) {
  if (value === undefined) return Infinity;
  if (typeof value === "string" && !isTemporal(t))
    throw new InvalidOperationError(
      "Duration tolerance requires a temporal key",
    );
  const n = typeof value === "string" ? duration(value) : value;
  if (!(n >= 0)) throw new RangeError("Expected a non-negative tolerance");
  return n;
}
function asOfGroups(
  data: Table,
  by: string[],
  values: readonly Value[],
  check: boolean,
) {
  const out = groups(getColumns(data, by), data.height, true);
  for (const [id, rows] of out) {
    const valid = rows.filter((i) => values[i] !== null);
    if (
      check &&
      valid.some(
        (row, i) => i && compare(values[valid[i - 1]], values[row]) > 0,
      )
    )
      throw new ComputeError("As-of keys must be sorted within each group");
    out.set(id, valid);
  }
  return out;
}
function findMatch(
  x: Value,
  rows: number[],
  v: readonly Value[],
  opts: AsOfOptions,
) {
  const bound = (upper: boolean) => {
    let lo = 0,
      hi = rows.length;
    while (lo < hi) {
      const mid = Math.floor((lo + hi) / 2),
        cmp = compare(v[rows[mid]], x);
      if (cmp < 0 || (upper && cmp === 0)) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  };
  const exact = opts.allowExactMatches !== false;
  const prev = rows[bound(exact) - 1],
    next = rows[bound(!exact)];
  if (opts.strategy === "forward") return next;
  if (opts.strategy !== "nearest") return prev;
  if (
    prev !== undefined &&
    (next === undefined ||
      compare(v[prev], x) === 0 ||
      distance(x, v[prev]) < distance(x, v[next]))
  )
    return prev;
  if (next === undefined) return undefined;
  let i = bound(!exact);
  while (i + 1 < rows.length && compare(v[rows[i + 1]], v[next]) === 0) i++;
  return rows[i];
}
export function joinAsOf(a: Table, b: Table, opts: AsOfOptions): Table {
  const [l, r] = keys(opts);
  const byLeft = names(opts.by ?? opts.byLeft ?? []),
    byRight = names(opts.by ?? opts.byRight ?? []);
  checkKeys(a, b, [...l, ...byLeft], [...r, ...byRight]);
  const { values: lv, dtype } = column(a, l[0]),
    rv = column(b, r[0]).values;
  if (!isNumeric(dtype) && !isTemporal(dtype) && dtype !== "String")
    throw new InvalidOperationError(
      "As-of keys require numeric, string or temporal data",
    );
  if (
    dtype === "String" &&
    (opts.strategy === "nearest" || opts.tolerance !== undefined)
  )
    throw new InvalidOperationError(
      "Distance requires numeric or temporal data",
    );
  const limit = tolerance(opts.tolerance, dtype),
    check = opts.checkSortedness !== false;
  const left = asOfGroups(a, byLeft, lv, check),
    right = asOfGroups(b, byRight, rv, check);
  const matches = Array<number>(a.height).fill(-1);
  for (const [id, rows] of left) {
    const candidates = right.get(id);
    if (!candidates?.length) continue;
    for (const i of rows) {
      const match = findMatch(lv[i], candidates, rv, opts);
      if (
        match !== undefined &&
        (opts.tolerance === undefined || distance(lv[i], rv[match]) <= limit)
      )
        matches[i] = match;
    }
  }
  const shared = byLeft.filter((k, i) => k === byRight[i]);
  const merge =
    opts.coalesce !== false && l[0] === r[0] ? [...l, ...shared] : shared;
  return assemble(
    a,
    b,
    merge,
    merge,
    { left: indices(a.height), right: matches },
    { suffix: opts.suffix, coalesce: true },
  );
}
