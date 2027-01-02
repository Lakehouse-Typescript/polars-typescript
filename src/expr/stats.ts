import {
  type Value,
  type DataType,
  checkInt,
  isBig,
  isNumeric,
  isTemporal,
  InvalidOperationError,
  List,
} from "../core/types.js";
import { key, compare, order } from "../core/values.js";
import { type Vector, type Kernel, derive, expectType } from "./kernel.js";
export type Aggregate =
  | "len"
  | "count"
  | "nullCount"
  | "nUnique"
  | "first"
  | "last"
  | "min"
  | "max"
  | "sum"
  | "product"
  | "mean"
  | "median"
  | "quantile"
  | "var"
  | "std"
  | "any"
  | "all"
  | "implode"
  | "argMin"
  | "argMax";
export type Interpolation =
  "nearest" | "higher" | "lower" | "midpoint" | "linear" | "equiprobable";
export type RankMethod = "average" | "min" | "max" | "dense" | "ordinal";
export interface AggOptions {
  ddof?: number;
  q?: number;
  interpolation?: Interpolation;
  ignoreNulls?: boolean;
}
export function outputType(op: Aggregate, t: DataType): DataType {
  switch (op) {
    case "len":
    case "count":
    case "nullCount":
    case "nUnique":
    case "argMin":
    case "argMax":
      return "UInt32";
    case "implode":
      return List(t);
    case "any":
    case "all":
      expectType(t, ["Boolean"], op);
      return "Boolean";
    case "mean":
    case "median":
    case "quantile":
    case "var":
    case "std":
    case "sum":
    case "product":
      if (t === "Null") return t;
      if (isTemporal(t) && (op === "mean" || op === "median"))
        return "Datetime";
      if (!isNumeric(t) && t !== "Boolean")
        throw new InvalidOperationError(`${op} requires numeric input`);
      if (op === "sum" && (t === "Int32" || t === "UInt32")) return "Float64";
      if (op === "sum" || op === "product")
        return t === "Boolean" ? "UInt32" : t;
      return "Float64";
    default:
      return t;
  }
}
function quantile(values: Value[], q: number, mode: Interpolation) {
  if (!(q >= 0 && q <= 1))
    throw new RangeError("Quantile must be between 0 and 1");
  values.sort(compare);
  const at = q * (values.length - 1);
  const lo = Math.floor(at),
    hi = Math.ceil(at);
  if (mode === "nearest") return Number(values[Math.round(at)]);
  if (mode === "equiprobable")
    return Number(values[Math.max(0, Math.ceil(q * values.length) - 1)]);
  if (mode === "higher" || lo === hi) return Number(values[hi]);
  if (mode === "lower") return Number(values[lo]);
  const a = Number(values[lo]),
    b = Number(values[hi]);
  return a + (b - a) * (mode === "linear" ? at - lo : 0.5);
}
// A 32-bit column can have a wider sum. Never narrow it back to its input dtype.
export function addNumber(total: number, x: number, t: DataType) {
  const next = total + x;
  if ((t === "Int32" || t === "UInt32") && !Number.isSafeInteger(next))
    throw new RangeError(
      "Unsafe integer sum. Cast to Int64 or UInt64 before summing.",
    );
  return next;
}
export function normalizeInt(n: number, t: DataType): number {
  return t === "Int32" ? n | 0 : t === "UInt32" ? n >>> 0 : n;
}
export function normalizeBig(n: bigint, t: DataType): bigint {
  return t === "UInt64" ? BigInt.asUintN(64, n) : BigInt.asIntN(64, n);
}
export function aggregate(
  v: Vector,
  t: DataType,
  op: Aggregate,
  options: AggOptions = {},
): Value {
  switch (op) {
    case "len":
      return v.length;
    case "first":
      return v[0] ?? null;
    case "last":
      return v.at(-1) ?? null;
    case "implode":
      return v;
    case "count":
    case "nullCount": {
      let n = 0;
      for (const x of v) if (x === null) n++;
      return op === "count" ? v.length - n : n;
    }
    case "nUnique":
      return new Set(v.map(key)).size;
    case "any":
    case "all": {
      const seek = op === "any";
      if (v.includes(seek)) return seek;
      if (options.ignoreNulls === false && v.includes(null)) return null;
      return !seek;
    }
    case "min":
    case "max":
    case "argMax":
    case "argMin": {
      let idx = -1;
      const sign = op === "min" || op === "argMin" ? 1 : -1;
      for (let i = 0; i < v.length; i++) {
        const x = v[i];
        if (
          x !== null &&
          (idx === -1 ||
            (Number.isNaN(v[idx]) && !Number.isNaN(x)) ||
            (!Number.isNaN(x) && compare(x, v[idx]) * sign < 0))
        )
          idx = i;
      }
      if (idx < 0) return null;
      return op === "argMax" || op === "argMin" ? idx : v[idx];
    }
    case "sum":
    case "product": {
      if (t === "Null") return null;
      const sum = op === "sum";
      if (isBig(t)) {
        let n = sum ? 0n : 1n;
        for (const x of v)
          if (x !== null) n = sum ? n + (x as bigint) : n * (x as bigint);
        return normalizeBig(n, t);
      }
      let n = sum ? 0 : 1;
      for (const x of v)
        if (x !== null)
          n = sum
            ? addNumber(n, Number(x), t)
            : t === "Float64"
              ? n * Number(x)
              : Math.imul(n, Number(x));
      return sum ? n : normalizeInt(n, t);
    }
    case "median":
    case "quantile": {
      const items = v.filter((x) => x !== null);
      if (!items.length) return null;
      const result = quantile(
        items,
        options.q ?? 0.5,
        op === "median" ? "linear" : (options.interpolation ?? "nearest"),
      );
      return isTemporal(t) ? new Date(result) : result;
    }
    default: {
      let n = 0,
        mean = 0,
        m2 = 0,
        total = 0;
      for (const x of v)
        if (x !== null) {
          const num = Number(x),
            delta = num - mean;
          mean += delta / ++n;
          m2 += delta * (num - mean);
          total += num;
        }
      if (op === "mean")
        return n ? (isTemporal(t) ? new Date(total / n) : total / n) : null;
      const ddof = options.ddof ?? 1;
      if (n <= ddof) return null;
      const variance = m2 / (n - ddof);
      return op === "std" ? Math.sqrt(variance) : variance;
    }
  }
}
export function reduce(
  k: Kernel,
  op: Aggregate,
  opts: AggOptions = {},
): Kernel {
  if (opts.ddof !== undefined) checkInt(opts.ddof, "ddof");
  if (opts.q !== undefined && !(opts.q >= 0 && opts.q <= 1))
    throw new RangeError("Quantile must be between 0 and 1");
  const result = derive(
    [k],
    outputType(op, k.dtype),
    (ctx) => [aggregate(k.run(ctx), k.dtype, op, opts)],
    { local: false, scalar: true },
  );
  if (
    !k.local ||
    k.scalar ||
    (isTemporal(k.dtype) && op === "mean") ||
    op === "nUnique" ||
    op === "implode" ||
    op === "quantile" ||
    op === "median"
  )
    return result;
  return { ...result, reduction: { op, input: k, options: opts } };
}
export function ranks(
  v: Vector,
  method: RankMethod,
  descending: boolean,
): Vector {
  const idx: number[] = [];
  for (let i = 0; i < v.length; i++) if (v[i] !== null) idx.push(i);
  idx.sort((a, b) => order(v[a], v[b], descending));
  const out: Value[] = Array(v.length).fill(null);
  let dense = 0;
  for (let start = 0; start < idx.length;) {
    let end = start + 1;
    while (end < idx.length && compare(v[idx[start]], v[idx[end]]) === 0) end++;
    dense++;
    for (let i = start; i < end; i++) {
      switch (method) {
        case "average":
          out[idx[i]] = (start + 1 + end) / 2;
          break;
        case "min":
          out[idx[i]] = start + 1;
          break;
        case "max":
          out[idx[i]] = end;
          break;
        case "ordinal":
          out[idx[i]] = i + 1;
          break;
        case "dense":
          out[idx[i]] = dense;
          break;
        default:
          throw new InvalidOperationError("Unknown rank method");
      }
    }
    start = end;
  }
  return out;
}
export interface RollingOptions {
  minSamples?: number;
  center?: boolean;
  ddof?: number;
}
function rollingExtreme(
  v: Vector,
  width: number,
  min: number,
  center: boolean,
  sign: number,
) {
  // Keep only indices that can still become the extreme of a later window.
  const queue = new Uint32Array(Math.min(width, v.length));
  const out: Value[] = [];
  let front = 0,
    back = 0,
    left = 0,
    right = 0,
    n = 0,
    nans = 0;
  for (let i = 0; i < v.length; i++) {
    const start = i - (center ? Math.floor(width / 2) : width - 1);
    const end = Math.min(v.length, start + width);
    while (left < start) {
      const x = v[left++];
      if (x !== null) n--;
      if (Number.isNaN(x)) nans--;
    }
    while (front < back && queue[front % queue.length] < left) front++;
    while (right < end) {
      const idx = right++,
        x = v[idx];
      if (x === null) continue;
      n++;
      if (Number.isNaN(x)) {
        nans++;
        continue;
      }
      while (
        front < back &&
        compare(x, v[queue[(back - 1) % queue.length]]) * sign <= 0
      )
        back--;
      queue[back++ % queue.length] = idx;
    }
    out.push(n < min ? null : nans ? NaN : v[queue[front % queue.length]]);
  }
  return out;
}
export function rolling(
  k: Kernel,
  op: "sum" | "mean" | "min" | "max" | "std" | "var" | "median",
  width: number,
  options: RollingOptions,
): Kernel {
  checkInt(width, "windowSize", 1);
  const min = checkInt(options.minSamples ?? width, "minSamples", 1);
  if (min > width) throw new RangeError("minSamples exceeds windowSize");
  if (options.ddof !== undefined) checkInt(options.ddof, "ddof");
  const dtype = outputType(op, k.dtype);
  return derive(
    [k],
    dtype,
    (ctx) => {
      const v = k.run(ctx);
      if (op === "min" || op === "max")
        return rollingExtreme(
          v,
          width,
          min,
          !!options.center,
          op === "min" ? 1 : -1,
        );
      const result: Value[] = [];
      let bigTotal = 0n;
      let left = 0,
        right = 0,
        n = 0,
        total = 0,
        nonFinite = 0;
      function update(x: Value, sign: number) {
        if (x === null) return;
        n += sign;
        if (op === "sum" || op === "mean") {
          if (typeof x === "bigint") bigTotal += sign === 1 ? x : -x;
          else if (Number.isFinite(Number(x)))
            total = addNumber(
              total,
              Number(x) * sign,
              op === "sum" ? k.dtype : "Float64",
            );
          else nonFinite += sign;
        }
      }
      for (let i = 0; i < v.length; i++) {
        const start = i - (options.center ? Math.floor(width / 2) : width - 1);
        const end = Math.min(v.length, start + width);
        while (left < start) update(v[left++], -1);
        while (right < end) update(v[right++], 1);
        if (n < min) result.push(null);
        else if (isBig(k.dtype) && (op === "sum" || op === "mean"))
          result.push(
            op === "sum"
              ? normalizeBig(bigTotal, k.dtype)
              : Number(bigTotal) / n,
          );
        else if (op === "mean" && isTemporal(k.dtype))
          result.push(new Date(total / n));
        else if (
          (op === "sum" || op === "mean") &&
          !nonFinite &&
          !isBig(dtype) &&
          Number.isFinite(total)
        )
          result.push(op === "sum" ? normalizeInt(total, dtype) : total / n);
        else result.push(aggregate(v.slice(left, right), k.dtype, op, options));
      }
      return result;
    },
    { local: false },
  );
}
