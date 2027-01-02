import {
  type Value,
  type Names,
  ShapeError,
  checkInt,
  names,
  type DataType,
  isBig,
} from "../core/types.js";
import { groups } from "../core/table.js";
import { compare, order } from "../core/values.js";
import {
  type Kernel,
  type Resolve,
  type Expression,
  type Vector,
  derive,
  field,
  materialize,
} from "./kernel.js";
import { aggregate, outputType, normalizeInt, normalizeBig } from "./stats.js";
export interface OverOptions {
  orderBy?: Names;
  descending?: boolean;
  nullsLast?: boolean;
  mappingStrategy?: "groupToRows" | "join";
}
export function over(expr: Expression, by: Names, opts: OverOptions): Resolve {
  const keys = names(by),
    sort = names(opts.orderBy ?? []);
  return (schema, exclude) => {
    const byCols = keys.map((name) => field(name, schema)),
      sortCols = sort.map((name) => field(name, schema));
    return expr.resolve(schema, exclude).map((k) => {
      const list = opts.mappingStrategy === "join" && !k.scalar;
      return derive(
        [k, ...byCols, ...sortCols],
        list ? { kind: "List", inner: k.dtype } : k.dtype,
        (ctx) => {
          const out: Value[] = Array(ctx.height);
          const orders = sortCols.map((c) => c.run(ctx));
          for (const rows of groups(
            byCols.map((c) => c.run(ctx)),
            ctx.height,
          ).values()) {
            if (orders.length)
              rows.sort((a, b) => {
                for (const v of orders) {
                  const diff = order(
                    v[a],
                    v[b],
                    opts.descending,
                    opts.nullsLast,
                  );
                  if (diff) return diff;
                }
                return 0;
              });
            const group = ctx.subset(rows);
            if (list) {
              const result = k.run(group);
              for (const row of rows) out[row] = result;
            } else {
              const result = materialize(k, group, rows.length);
              rows.forEach((row, i) => (out[row] = result[i]));
            }
          }
          return out;
        },
        { scalar: false, local: false },
      );
    });
  };
}
export function cumulative(
  k: Kernel,
  op: "min" | "max" | "sum" | "product" | "count",
  reverse: boolean,
) {
  const dtype = outputType(op, k.dtype);
  return derive(
    [k],
    dtype,
    (ctx) => {
      const values = k.run(ctx),
        result = new Array<Value>(values.length);
      let total: Value = null,
        count = 0;
      for (let i = 0; i < values.length; i++) {
        const j = reverse ? values.length - 1 - i : i,
          x = values[j];
        if (x !== null) count++;
        if (op === "count") result[j] = count;
        else if (x === null) result[j] = null;
        else {
          if (op === "min" || op === "max") {
            if (
              total === null ||
              Number.isNaN(total) ||
              (!Number.isNaN(x) &&
                compare(x, total) * (op === "min" ? 1 : -1) < 0)
            )
              total = x;
          } else
            total = aggregate(
              [total, x],
              op === "sum" && k.dtype !== "Boolean" ? k.dtype : dtype,
              op,
            );
          result[j] = total;
        }
      }
      return result;
    },
    { local: false },
  );
}
export function fill(v: Vector, reverse: boolean, limit?: number): Vector {
  if (limit !== undefined) checkInt(limit, "limit");
  const out = v.slice();
  let last: Value = null,
    n = 0;
  for (let i = 0; i < v.length; i++) {
    const j = reverse ? v.length - i - 1 : i;
    if (v[j] !== null) {
      last = v[j];
      n = 0;
    } else if (limit === undefined || ++n <= limit) out[j] = last;
  }
  return out;
}
export function interpolate(v: Vector): Vector {
  const out: Value[] = v.map((x) => (x === null ? null : Number(x)));
  let last = -1;
  for (let i = 0; i < v.length; i++)
    if (v[i] !== null) {
      if (last !== -1)
        for (let j = last + 1; j < i; j++)
          out[j] =
            Number(v[last]) +
            ((Number(v[i]) - Number(v[last])) * (j - last)) / (i - last);
      last = i;
    }
  return out;
}
export function shift(v: Vector, n: number, value: Value): Vector {
  checkInt(n, "shift", Number.MIN_SAFE_INTEGER);
  return v.map((_, i) => (i - n < 0 || i - n >= v.length ? value : v[i - n]));
}
export function diff(v: Vector, n: number, t: DataType): Vector {
  const shifted = shift(v, n, null);
  return v.map((x, i) => {
    const y = shifted[i];
    if (y === null || x === null) return null;
    if (isBig(t)) return normalizeBig((x as bigint) - (y as bigint), "Int64");
    if (t === "UInt32") return BigInt(Number(x) - Number(y));
    return normalizeInt(Number(x) - Number(y), t);
  });
}
export function filterVector(v: Vector, mask: Vector): Vector {
  if (v.length !== mask.length) throw new ShapeError("Filter length mismatch");
  return v.filter((_, i) => mask[i] === true);
}
