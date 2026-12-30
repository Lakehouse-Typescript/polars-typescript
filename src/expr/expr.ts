import { modes, valueCounts, type ValueCountsOptions } from "./frequency.js";
import {
  type Value,
  type DataType,
  type Names,
  type Closed,
  checkInt,
  cloneType,
  names,
  common,
  infer,
  InvalidOperationError,
  isNumeric,
  isBig,
} from "../core/types.js";
import { cast, copy, key, order, compare } from "../core/values.js";
import {
  type Resolve,
  type Kernel,
  type IntoExpr,
  type OutputType,
  type Vector,
  derive,
  field,
  combine,
  elementwise,
  expectType,
  materialize,
} from "./kernel.js";
import { type Binary, binary } from "./binary.js";
import {
  type OverOptions,
  over,
  fill,
  interpolate,
  shift,
  diff,
  filterVector,
  cumulative,
} from "./window.js";
import {
  type Aggregate,
  type AggOptions,
  type RankMethod,
  type Interpolation,
  type RollingOptions,
  reduce,
  normalizeBig,
  normalizeInt,
  ranks,
  rolling,
} from "./stats.js";
import {
  StringMethods,
  DateMethods,
  ListMethods,
  StructMethods,
} from "./namespaces.js";
export type Operand = Value | Expr;
export type SortOptions = { descending?: boolean; nullsLast?: boolean };
export class Expr {
  constructor(readonly resolve: Resolve) {}
  private transform(fn: (kernel: Kernel) => Kernel): Expr {
    return new Expr((schema, exclude) => this.resolve(schema, exclude).map(fn));
  }
  private map = (
    type: OutputType,
    fn: (x: Value, t: DataType) => Value,
  ): Expr =>
    this.transform((k) =>
      derive([k], typeof type === "function" ? type(k.dtype) : type, (ctx) =>
        k.run(ctx).map((x) => fn(x, k.dtype)),
      ),
    );
  private vector(
    fn: (v: Vector, t: DataType) => Vector,
    type: OutputType = (t) => t,
    variable = false,
  ) {
    return this.transform((k) =>
      derive(
        [k],
        typeof type === "function" ? type(k.dtype) : type,
        (ctx) => fn(k.run(ctx), k.dtype),
        { local: false, scalar: k.scalar && !variable },
      ),
    );
  }
  private op(op: Binary, b: Operand) {
    return new Expr(combine([this, operand(b)], ([x, y]) => binary(x, y, op)));
  }
  private agg(op: Aggregate, opts?: AggOptions) {
    return this.transform((k) => reduce(k, op, opts));
  }
  alias(name: string) {
    return this.rename(() => name);
  }
  private rename(fn: (s: string) => string) {
    return this.transform((k) => ({ ...k, name: fn(k.name) }));
  }
  get name() {
    return {
      prefix: (s: string) => this.rename((name) => s + name),
      suffix: (s: string) => this.rename((name) => name + s),
      map: (fn: (s: string) => string) => this.rename(fn),
    };
  }
  exclude(...fields: Names[]) {
    const skip = new Set(fields.flatMap(names));
    return new Expr((schema, exclude) =>
      this.resolve(schema, exclude).filter((k) => !skip.has(k.name)),
    );
  }
  get str() {
    return new StringMethods(this.map);
  }
  get dt() {
    return new DateMethods(this.map);
  }
  get list() {
    return new ListMethods(this.map);
  }
  get struct() {
    const methods = new StructMethods(this.map);
    return { field: (name: string) => methods.field(name).alias(name) };
  }
  cast(dtype: DataType, options: { strict?: boolean } = {}) {
    const type = cloneType(dtype);
    return this.map(type, (x) => cast(x, type, options.strict));
  }
  add(v: Operand) {
    return this.op("add", v);
  }
  sub(v: Operand) {
    return this.op("sub", v);
  }
  mul(v: Operand) {
    return this.op("mul", v);
  }
  div(v: Operand) {
    return this.op("div", v);
  }
  floorDiv(v: Operand) {
    return this.op("floorDiv", v);
  }
  mod(v: Operand) {
    return this.op("mod", v);
  }
  pow(v: Operand) {
    return this.op("pow", v);
  }
  eq(v: Operand) {
    return this.op("eq", v);
  }
  ne(v: Operand) {
    return this.op("neq", v);
  }
  eqMissing(v: Operand) {
    return this.op("eqMissing", v);
  }
  neMissing(v: Operand) {
    return this.op("neMissing", v);
  }
  gt(v: Operand) {
    return this.op("gt", v);
  }
  ge(v: Operand) {
    return this.op("gte", v);
  }
  lt(v: Operand) {
    return this.op("lt", v);
  }
  le(v: Operand) {
    return this.op("lte", v);
  }
  and(v: Operand) {
    return this.op("and", v);
  }
  or(v: Operand) {
    return this.op("or", v);
  }
  xor(v: Operand) {
    return this.op("xor", v);
  }
  not() {
    return this.map(
      (t) => {
        expectType(t, ["Boolean"], "not");
        return "Boolean";
      },
      (x) => (x === null ? null : !x),
    );
  }
  isBetween(lower: Operand, upper: Operand, closed: Closed = "both") {
    return (
      closed === "both" || closed === "left" ? this.ge(lower) : this.gt(lower)
    ).and(
      closed === "both" || closed === "right" ? this.le(upper) : this.lt(upper),
    );
  }
  isIn(values: readonly Value[], options: { nullsEqual?: boolean } = {}) {
    const keys = new Set(values.map(key));
    return this.map("Boolean", (x) =>
      x === null && !options.nullsEqual ? null : keys.has(key(x)),
    );
  }
  private nullCheck(missing: boolean) {
    return this.transform((k) =>
      derive(
        [k],
        "Boolean",
        (ctx) => k.run(ctx).map((x) => (x === null) === missing),
        {
          predicate:
            k.direct === undefined
              ? undefined
              : { column: k.direct, op: missing ? "is-null" : "not-null" },
        },
      ),
    );
  }
  isNull() {
    return this.nullCheck(true);
  }
  isNotNull() {
    return this.nullCheck(false);
  }
  isNan() {
    return this.map("Boolean", (x) => (x === null ? null : Number.isNaN(x)));
  }
  isNotNan() {
    return this.isNan().not();
  }
  isFinite() {
    return this.map("Boolean", (x) =>
      x === null ? null : Number.isFinite(x) || typeof x === "bigint",
    );
  }
  isInfinite() {
    return this.map("Boolean", (x) =>
      x === null ? null : x === Infinity || x === -Infinity,
    );
  }
  fillNull(v: Operand) {
    return this.op("fillNull", v);
  }
  fillNan(v: Operand) {
    return this.op("fillNan", v);
  }
  dropNulls() {
    return this.vector((v) => v.filter((x) => x !== null), undefined, true);
  }
  dropNans() {
    return this.vector(
      (v) => v.filter((x) => !Number.isNaN(x)),
      undefined,
      true,
    );
  }
  forwardFill(limit?: number) {
    return this.vector((v) => fill(v, false, limit));
  }
  backwardFill(limit?: number) {
    return this.vector((v) => fill(v, true, limit));
  }
  interpolate() {
    return this.vector(interpolate, numericFloat);
  }
  abs() {
    return this.map(numeric, (x, t) => {
      if (x === null) return null;
      if (typeof x === "bigint") return normalizeBig(x < 0n ? -x : x, t);
      return normalizeInt(Math.abs(Number(x)), t);
    });
  }
  neg() {
    return this.mul(-1);
  }
  sqrt() {
    return this.math(Math.sqrt);
  }
  exp() {
    return this.math(Math.exp);
  }
  log(base = Math.E) {
    return this.math((x) => Math.log(x) / Math.log(base));
  }
  floor() {
    return this.map(numeric, (x) =>
      typeof x === "number" ? Math.floor(x) : x,
    );
  }
  ceil() {
    return this.map(numeric, (x) => (typeof x === "number" ? Math.ceil(x) : x));
  }
  private math(fn: (n: number) => number) {
    return this.map(numericFloat, (x) => (x === null ? null : fn(Number(x))));
  }
  round(decimals = 0) {
    checkInt(decimals, "decimals");
    const factor = 10 ** decimals;
    return this.map(numeric, (x) => {
      if (x === null || typeof x === "bigint") return x;
      const n = Number(x) * factor,
        lo = Math.floor(n);
      if (!Number.isFinite(n)) return x;
      return (n - lo === 0.5 && lo % 2 === 0 ? lo : Math.round(n)) / factor;
    });
  }
  clip(lower?: Operand, upper?: Operand) {
    const inputs = [this, operand(lower ?? null), operand(upper ?? null)];
    return new Expr(
      combine(inputs, ([x, lo, hi]) => {
        const t = common(numeric(x.dtype), common(lo.dtype, hi.dtype));
        return elementwise([x, lo, hi], t, (v, a, b) => {
          if (v === null || Number.isNaN(v)) return v;
          if (a !== null && compare(v, a) < 0) return cast(a, t);
          if (b !== null && compare(v, b) > 0) return cast(b, t);
          return cast(v, t);
        });
      }),
    );
  }
  mapElements(
    fn: (value: Value) => Value,
    returnType: DataType,
    options: { skipNulls?: boolean } = {},
  ) {
    return this.map(returnType, (x) =>
      x === null && options.skipNulls !== false
        ? null
        : cast(fn(copy(x)), returnType),
    ).transform((k) => ({ ...k, local: false }));
  }
  count() {
    return this.agg("count");
  }
  len() {
    return this.agg("len");
  }
  nullCount() {
    return this.agg("nullCount");
  }
  sum() {
    return this.agg("sum");
  }
  product() {
    return this.agg("product");
  }
  min() {
    return this.agg("min");
  }
  max() {
    return this.agg("max");
  }
  mean() {
    return this.agg("mean");
  }
  median() {
    return this.agg("median");
  }
  std(ddof = 1) {
    return this.agg("std", { ddof });
  }
  var(ddof = 1) {
    return this.agg("var", { ddof });
  }
  quantile(q: number, interpolation: Interpolation = "nearest") {
    return this.agg("quantile", { q, interpolation });
  }
  first() {
    return this.agg("first");
  }
  last() {
    return this.agg("last");
  }
  nUnique() {
    return this.agg("nUnique");
  }
  argMin() {
    return this.agg("argMin");
  }
  argMax() {
    return this.agg("argMax");
  }
  any(ignoreNulls = true) {
    return this.agg("any", { ignoreNulls });
  }
  all(ignoreNulls = true) {
    return this.agg("all", { ignoreNulls });
  }
  implode() {
    return this.agg("implode");
  }
  unique() {
    return this.vector(
      (v) => [...new Map(v.map((x) => [key(x), x])).values()],
      undefined,
      true,
    );
  }
  mode() {
    return this.vector(modes, undefined, true);
  }
  valueCounts(options: ValueCountsOptions = {}) {
    return this.transform((k) => valueCounts(k, options));
  }
  topK(k = 5) {
    return this.sort({ descending: true, nullsLast: true }).head(k);
  }
  bottomK(k = 5) {
    return this.sort({ nullsLast: true }).head(k);
  }
  private duplicates(duplicate: boolean) {
    return this.vector((v) => {
      const seen = new Set<string>(),
        dups = new Set<string>();
      for (const x of v) {
        const id = key(x);
        if (seen.has(id)) dups.add(id);
        seen.add(id);
      }
      return v.map((x) => dups.has(key(x)) === duplicate);
    }, "Boolean");
  }
  isUnique() {
    return this.duplicates(false);
  }
  isDuplicated() {
    return this.duplicates(true);
  }
  sort(options: SortOptions = {}) {
    return this.vector((v) =>
      v
        .slice()
        .sort((a, b) => order(a, b, options.descending, options.nullsLast)),
    );
  }
  sortBy(by: IntoExpr, options: SortOptions = {}) {
    return new Expr(
      combine([this, asExpr(by)], ([k, sort]) =>
        derive(
          [k, sort],
          k.dtype,
          (ctx) => {
            const v = k.run(ctx),
              s = materialize(sort, ctx, v.length);
            return v
              .map((_, i) => i)
              .sort((a, b) =>
                order(s[a], s[b], options.descending, options.nullsLast),
              )
              .map((i) => v[i]);
          },
          { local: false, scalar: false },
        ),
      ),
    );
  }
  reverse() {
    return this.vector((v) => v.slice().reverse());
  }
  slice(offset: number, length?: number) {
    checkInt(offset, "offset", Number.MIN_SAFE_INTEGER);
    if (length !== undefined) checkInt(length, "length");
    return this.vector(
      (v) => {
        const start = offset < 0 ? Math.max(0, v.length + offset) : offset;
        return v.slice(
          start,
          length === undefined ? undefined : start + length,
        );
      },
      undefined,
      true,
    );
  }
  head(n = 10) {
    return this.slice(0, n);
  }
  tail(n = 10) {
    return this.slice(-checkInt(n, "n"), n);
  }
  filter(predicate: Expr) {
    return new Expr(
      combine([this, predicate], ([k, p]) => {
        expectType(p.dtype, ["Boolean"], "filter");
        return derive(
          [k, p],
          k.dtype,
          (ctx) => {
            const v = k.run(ctx);
            return filterVector(v, materialize(p, ctx, v.length));
          },
          { scalar: false, local: false },
        );
      }),
    );
  }
  shift(n = 1, fillValue: Value = null) {
    return this.vector((v, t) => shift(v, n, cast(fillValue, t)));
  }
  diff(n = 1) {
    return this.vector(
      (v, t) => diff(v, n, t),
      (t) => {
        numeric(t);
        return t === "UInt32" || t === "UInt64" ? "Int64" : t;
      },
    );
  }
  pctChange(n = 1) {
    return this.div(this.shift(n)).sub(1);
  }
  rank(method: RankMethod = "average", options: { descending?: boolean } = {}) {
    return this.vector(
      (v) => ranks(v, method, !!options.descending),
      method === "average" ? "Float64" : "UInt32",
    );
  }
  cumSum(reverse = false) {
    return this.transform((k) => cumulative(k, "sum", reverse));
  }
  cumProd(reverse = false) {
    return this.transform((k) => cumulative(k, "product", reverse));
  }
  cumMin(reverse = false) {
    return this.transform((k) => cumulative(k, "min", reverse));
  }
  cumMax(reverse = false) {
    return this.transform((k) => cumulative(k, "max", reverse));
  }
  cumCount(reverse = false) {
    return this.transform((k) => cumulative(k, "count", reverse));
  }
  rollingSum(n: number, opts: RollingOptions = {}) {
    return this.transform((k) => rolling(k, "sum", n, opts));
  }
  rollingMean(n: number, opts: RollingOptions = {}) {
    return this.transform((k) => rolling(k, "mean", n, opts));
  }
  rollingMin(n: number, opts: RollingOptions = {}) {
    return this.transform((k) => rolling(k, "min", n, opts));
  }
  rollingMax(n: number, opts: RollingOptions = {}) {
    return this.transform((k) => rolling(k, "max", n, opts));
  }
  rollingStd(n: number, opts: RollingOptions = {}) {
    return this.transform((k) => rolling(k, "std", n, opts));
  }
  rollingVar(n: number, opts: RollingOptions = {}) {
    return this.transform((k) => rolling(k, "var", n, opts));
  }
  rollingMedian(n: number, opts: RollingOptions = {}) {
    return this.transform((k) => rolling(k, "median", n, opts));
  }
  over(by: Names, options: OverOptions = {}) {
    return new Expr(over(this, by, options));
  }
}
function numeric(t: DataType): DataType {
  if (t !== "Null" && !isNumeric(t))
    throw new InvalidOperationError("Expected numeric input");
  return t;
}
function numericFloat(t: DataType): DataType {
  numeric(t);
  return "Float64";
}
export function asExpr(input: IntoExpr) {
  return typeof input === "string" ? col(input) : input;
}
export function col(name: Names, ...more: string[]): Expr {
  const fields = [...names(name), ...more];
  return new Expr((schema) => fields.map((k) => field(k, schema)));
}
export function lit(value: Value, dtype?: DataType): Expr {
  const t = cloneType(dtype ?? infer(value)),
    v = cast(value, t);
  return new Expr(() => [
    {
      name: "literal",
      scalar: true,
      local: true,
      deps: [],
      dtype: t,
      run: () => [v],
      literal: v,
    },
  ]);
}
export function operand(input: Operand): Expr {
  return input instanceof Expr ? input : lit(input);
}
export function len() {
  return new Expr(() => [
    {
      ...derive([], "UInt32", (ctx) => [ctx.height], {
        name: "len",
        local: false,
      }),
      reduction: { op: "len" },
    },
  ]);
}
export function selector(fn: (name: string, t: DataType) => boolean): Expr {
  return new Expr((schema, exclude) =>
    Object.entries(schema)
      .filter(([name, t]) => !exclude.has(name) && fn(name, t))
      .map(([name]) => field(name, schema)),
  );
}
export function all() {
  return selector(() => true);
}
export const selectors = {
  all,
  numeric: () => selector((_, t) => isNumeric(t)),
  integer: () =>
    selector((_, t) => isBig(t) || t === "Int32" || t === "UInt32"),
  string: () => selector((_, t) => t === "String"),
  boolean: () => selector((_, t) => t === "Boolean"),
  startsWith: (prefix: string) => selector((k) => k.startsWith(prefix)),
  endsWith: (suffix: string) => selector((k) => k.endsWith(suffix)),
  matches: (pattern: RegExp | string) => {
    const re = new RegExp(
      pattern,
      pattern instanceof RegExp ? pattern.flags.replace(/[gy]/g, "") : "u",
    );
    return selector((name) => re.test(name));
  },
};
export function when(condition: Expr) {
  return {
    // oxlint-disable-next-line unicorn/no-thenable -- Polars uses when().then().otherwise().
    then: (yes: Operand) => ({
      otherwise: (no: Operand) =>
        new Expr(
          combine([condition, operand(yes), operand(no)], ([p, a, b]) => {
            expectType(p.dtype, ["Boolean"], "when");
            const dtype = common(a.dtype, b.dtype);
            return elementwise(
              [p, a, b],
              dtype,
              (test, x, y) => cast(test === true ? x : y, dtype),
              { name: a.name },
            );
          }),
        ),
    }),
  };
}
