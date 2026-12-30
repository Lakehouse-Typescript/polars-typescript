import {
  type DataType,
  type Value,
  common,
  checkInt,
  isNumeric,
  Struct,
  List,
  InvalidOperationError,
  uniqueNames,
} from "../core/types.js";
import { cast } from "../core/values.js";
import {
  type Inputs,
  type Kernel,
  type IntoExpr,
  align,
  derive,
  combine,
  expand,
  elementwise,
} from "./kernel.js";
import { Expr, col, asExpr } from "./expr.js";
import { aggregate, outputType } from "./stats.js";
function horizontal(inputs: readonly Inputs[], fn: (ks: Kernel[]) => Kernel) {
  return new Expr((schema, exclude) => {
    const ks = expand(inputs, schema, exclude);
    if (!ks.length)
      throw new InvalidOperationError("Expected at least one input");
    return [fn(ks)];
  });
}
function supertype(ks: Kernel[]) {
  return ks.reduce<DataType>((t, k) => common(t, k.dtype), "Null");
}
function reduceRows(
  inputs: Inputs[],
  op: "sum" | "mean" | "min" | "max" | "any" | "all",
) {
  return horizontal(inputs, (ks) => {
    const t = supertype(ks);
    const dtype = outputType(op, t);
    return elementwise(ks, dtype, (...values) =>
      aggregate(
        values.map((x) => cast(x, t)),
        t,
        op,
        { ignoreNulls: false },
      ),
    );
  });
}
export function sumHorizontal(...inputs: Inputs[]) {
  return reduceRows(inputs, "sum");
}
export function meanHorizontal(...inputs: Inputs[]) {
  return reduceRows(inputs, "mean");
}
export function minHorizontal(...inputs: Inputs[]) {
  return reduceRows(inputs, "min");
}
export function maxHorizontal(...inputs: Inputs[]) {
  return reduceRows(inputs, "max");
}
export function allHorizontal(...inputs: Inputs[]) {
  return reduceRows(inputs, "all");
}
export function anyHorizontal(...inputs: Inputs[]) {
  return reduceRows(inputs, "any");
}
export function coalesce(...inputs: Inputs[]) {
  return horizontal(inputs, (ks) => {
    const dtype = supertype(ks);
    return elementwise(ks, dtype, (...values) =>
      cast(values.find((x) => x !== null) ?? null, dtype),
    );
  });
}
export function concatStr(
  inputs: Inputs,
  options: { separator?: string; ignoreNulls?: boolean } = {},
) {
  return horizontal([inputs], (ks) =>
    elementwise(ks, "String", (...values) => {
      if (!options.ignoreNulls && values.includes(null)) return null;
      return values
        .filter((x) => x !== null)
        .map((x) => cast(x, "String"))
        .join(options.separator ?? "");
    }),
  );
}
export function concatList(...inputs: Inputs[]) {
  return horizontal(inputs, (ks) => {
    const inner = ks.reduce<DataType>(
      (t, k) =>
        common(
          t,
          typeof k.dtype === "object" && k.dtype.kind === "List"
            ? k.dtype.inner
            : k.dtype,
        ),
      "Null",
    );
    return elementwise(ks, List(inner), (...values) => {
      const out: Value[] = [];
      for (let i = 0; i < values.length; i++) {
        const v = values[i],
          type = ks[i].dtype;
        if (typeof type === "object" && type.kind === "List") {
          if (v === null) return null;
          for (const x of v as Value[]) out.push(cast(x, inner));
        } else out.push(cast(v, inner));
      }
      return out;
    });
  });
}
export function struct(...inputs: Inputs[]) {
  return horizontal(inputs, (ks) => {
    uniqueNames(ks.map((k) => k.name));
    const dtype = Struct(Object.fromEntries(ks.map((k) => [k.name, k.dtype])));
    return elementwise(ks, dtype, (...values) =>
      Object.fromEntries(ks.map((k, i) => [k.name, values[i]])),
    );
  });
}
export function sum(name: string) {
  return col(name).sum();
}
export function min(name: string) {
  return col(name).min();
}
export function max(name: string) {
  return col(name).max();
}
export function mean(name: string) {
  return col(name).mean();
}
export function count(name: string) {
  return col(name).count();
}
export function first(name: string) {
  return col(name).first();
}
export function last(name: string) {
  return col(name).last();
}
export function nUnique(name: string) {
  return col(name).nUnique();
}
export function median(name: string) {
  return col(name).median();
}
function paired(a: IntoExpr, b: IntoExpr, ddof?: number) {
  if (ddof !== undefined) checkInt(ddof, "ddof");
  return new Expr(
    combine([asExpr(a), asExpr(b)], (ks) => {
      if (ks.some((k) => !isNumeric(k.dtype) && k.dtype !== "Null"))
        throw new InvalidOperationError("Expected numeric columns");
      return derive(
        ks,
        "Float64",
        (ctx) => {
          const {
            vectors: [x, y],
            length,
          } = align(ks, ctx);
          let n = 0,
            mx = 0,
            my = 0,
            xx = 0,
            yy = 0,
            xy = 0;
          for (let i = 0; i < length; i++) {
            const left = x[ks[0].scalar ? 0 : i],
              right = y[ks[1].scalar ? 0 : i];
            if (left === null || right === null) continue;
            const dx = Number(left) - mx,
              dy = Number(right) - my;
            n++;
            mx += dx / n;
            my += dy / n;
            xx += dx * (Number(left) - mx);
            yy += dy * (Number(right) - my);
            xy += dx * (Number(right) - my);
          }
          if (ddof !== undefined) return [n <= ddof ? null : xy / (n - ddof)];
          return [n ? xy / Math.sqrt(xx * yy) : null];
        },
        { local: false, scalar: true },
      );
    }),
  );
}
export function corr(a: IntoExpr, b: IntoExpr) {
  return paired(a, b);
}
export function cov(a: IntoExpr, b: IntoExpr, ddof = 1) {
  return paired(a, b, ddof);
}
