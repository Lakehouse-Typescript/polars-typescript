import { type ValueCountsOptions } from "../expr/frequency.js";
import {
  type Value,
  type Column,
  type ColumnInput,
  type DataType,
  ShapeError,
  checkInt,
} from "../core/types.js";
import { copy, makeColumn, compare } from "../core/values.js";
import { indexAt, table } from "../core/table.js";
import { type Expr, col, lit } from "../expr/expr.js";
import {
  type RankMethod,
  type Interpolation,
  type RollingOptions,
} from "../expr/stats.js";
import { type OutputType, context, one } from "../expr/kernel.js";
import {
  StringMethods,
  DateMethods,
  ListMethods,
  StructMethods,
} from "../expr/namespaces.js";
import { DataFrame, frame } from "./frame.js";
const storage = new WeakMap<Series, Column>();
export function valuesOf(s: Series) {
  return storage.get(s)!;
}
export function series(name: string, column: Column) {
  const s = new Series(name, []);
  storage.set(s, column);
  return s;
}
export class Series implements Iterable<Value> {
  readonly name: string;
  constructor(name: string, values: ColumnInput, dtype?: DataType);
  constructor(values: ColumnInput, dtype?: DataType);
  constructor(
    name: string | ColumnInput,
    values?: ColumnInput | DataType,
    dtype?: DataType,
  ) {
    this.name = typeof name === "string" ? name : "";
    storage.set(
      this,
      typeof name === "string"
        ? makeColumn(values as ColumnInput, dtype)
        : makeColumn(name, values as DataType | undefined),
    );
  }
  get dtype() {
    return valuesOf(this).dtype;
  }
  get length() {
    return valuesOf(this).values.length;
  }
  get(index: number) {
    return copy(valuesOf(this).values[indexAt(index, this.length)]);
  }
  item(index?: number) {
    if (index === undefined && this.length !== 1)
      throw new ShapeError("item() expects exactly one value or an index");
    return this.get(index ?? 0);
  }
  *[Symbol.iterator]() {
    for (const x of valuesOf(this).values) yield copy(x);
  }
  toArray() {
    return valuesOf(this).values.map(copy);
  }
  toList() {
    return this.toArray();
  }
  toFrame(name = this.name): DataFrame {
    return frame(table([[name, valuesOf(this)]]));
  }
  rename(name: string) {
    return series(name, valuesOf(this));
  }
  equals(
    other: Series,
    options: { nullEqual?: boolean; checkDtype?: boolean } = {},
  ) {
    if (
      this.length !== other.length ||
      (options.checkDtype &&
        JSON.stringify(this.dtype) !== JSON.stringify(other.dtype))
    )
      return false;
    const v = valuesOf(other).values;
    return valuesOf(this).values.every(
      (x, i) =>
        (x !== null || options.nullEqual !== false) && compare(x, v[i]) === 0,
    );
  }
  private map = (
    type: OutputType,
    fn: (value: Value, t: DataType) => Value,
  ): Series => {
    const { values, dtype } = valuesOf(this);
    return series(this.name, {
      dtype: typeof type === "function" ? type(dtype) : type,
      values: values.map((v) => fn(v, dtype)),
    });
  };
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
    return new StructMethods(this.map);
  }
  private apply(expr: Expr, other?: Series): Series {
    const columns = new Map([["x", valuesOf(this)]]);
    if (other) columns.set("y", valuesOf(other));
    const k = one(expr, { x: this.dtype, y: other?.dtype ?? "Null" });
    const values = k.run(context(table(columns)));
    return series(this.name, { dtype: k.dtype, values });
  }
  private op(
    name:
      | "add"
      | "sub"
      | "mul"
      | "div"
      | "mod"
      | "pow"
      | "floorDiv"
      | "eq"
      | "ne"
      | "gt"
      | "ge"
      | "lt"
      | "le"
      | "and"
      | "or"
      | "xor"
      | "eqMissing"
      | "fillNull"
      | "fillNan",
    value: Value | Series,
  ) {
    const other = value instanceof Series ? value : undefined;
    return this.apply(
      col("x")[name](value instanceof Series ? col("y") : lit(value)),
      other,
    );
  }
  add(v: Value | Series) {
    return this.op("add", v);
  }
  sub(v: Value | Series) {
    return this.op("sub", v);
  }
  mul(v: Value | Series) {
    return this.op("mul", v);
  }
  div(v: Value | Series) {
    return this.op("div", v);
  }
  floorDiv(v: Value | Series) {
    return this.op("floorDiv", v);
  }
  mod(v: Value | Series) {
    return this.op("mod", v);
  }
  pow(v: Value | Series) {
    return this.op("pow", v);
  }
  eq(v: Value | Series) {
    return this.op("eq", v);
  }
  eqMissing(v: Value | Series) {
    return this.op("eqMissing", v);
  }
  ne(v: Value | Series) {
    return this.op("ne", v);
  }
  gt(v: Value | Series) {
    return this.op("gt", v);
  }
  ge(v: Value | Series) {
    return this.op("ge", v);
  }
  lt(v: Value | Series) {
    return this.op("lt", v);
  }
  le(v: Value | Series) {
    return this.op("le", v);
  }
  and(v: Value | Series) {
    return this.op("and", v);
  }
  or(v: Value | Series) {
    return this.op("or", v);
  }
  xor(v: Value | Series) {
    return this.op("xor", v);
  }
  not() {
    return this.apply(col("x").not());
  }
  filter(mask: Series | readonly (boolean | null)[]) {
    return this.apply(
      col("x").filter(col("y")),
      mask instanceof Series ? mask : new Series(mask),
    );
  }
  isIn(values: readonly Value[]) {
    return this.apply(col("x").isIn(values));
  }
  isNull() {
    return this.apply(col("x").isNull());
  }
  isNotNull() {
    return this.apply(col("x").isNotNull());
  }
  isNan() {
    return this.apply(col("x").isNan());
  }
  isFinite() {
    return this.apply(col("x").isFinite());
  }
  isUnique() {
    return this.apply(col("x").isUnique());
  }
  isDuplicated() {
    return this.apply(col("x").isDuplicated());
  }
  fillNull(v: Value | Series) {
    return this.op("fillNull", v);
  }
  fillNan(v: Value | Series) {
    return this.op("fillNan", v);
  }
  dropNulls() {
    return this.apply(col("x").dropNulls());
  }
  cast(dtype: DataType, options: { strict?: boolean } = {}) {
    return this.apply(col("x").cast(dtype, options));
  }
  slice(offset: number, length?: number) {
    return this.apply(col("x").slice(offset, length));
  }
  head(n = 10) {
    return this.slice(0, n);
  }
  tail(n = 10) {
    return this.slice(-checkInt(n, "n"), n);
  }
  reverse() {
    return this.apply(col("x").reverse());
  }
  sort(options: { descending?: boolean; nullsLast?: boolean } = {}) {
    return this.apply(col("x").sort(options));
  }
  unique() {
    return this.apply(col("x").unique());
  }
  mode() {
    return this.apply(col("x").mode());
  }
  valueCounts(options: ValueCountsOptions = {}): DataFrame {
    return this.toFrame()
      .select(col(this.name).valueCounts(options))
      .unnest(this.name);
  }
  topK(k = 5) {
    return this.apply(col("x").topK(k));
  }
  bottomK(k = 5) {
    return this.apply(col("x").bottomK(k));
  }
  rank(method: RankMethod = "average", options: { descending?: boolean } = {}) {
    return this.apply(col("x").rank(method, options));
  }
  shift(n = 1, fillValue: Value = null) {
    return this.apply(col("x").shift(n, fillValue));
  }
  diff(n = 1) {
    return this.apply(col("x").diff(n));
  }
  pctChange(n = 1) {
    return this.apply(col("x").pctChange(n));
  }
  abs() {
    return this.apply(col("x").abs());
  }
  sqrt() {
    return this.apply(col("x").sqrt());
  }
  round(decimals = 0) {
    return this.apply(col("x").round(decimals));
  }
  forwardFill(limit?: number) {
    return this.apply(col("x").forwardFill(limit));
  }
  backwardFill(limit?: number) {
    return this.apply(col("x").backwardFill(limit));
  }
  interpolate() {
    return this.apply(col("x").interpolate());
  }
  cumSum(reverse = false) {
    return this.apply(col("x").cumSum(reverse));
  }
  cumProd(reverse = false) {
    return this.apply(col("x").cumProd(reverse));
  }
  cumCount(reverse = false) {
    return this.apply(col("x").cumCount(reverse));
  }
  cumMin(reverse = false) {
    return this.apply(col("x").cumMin(reverse));
  }
  cumMax(reverse = false) {
    return this.apply(col("x").cumMax(reverse));
  }
  rollingMean(n: number, opts: RollingOptions = {}) {
    return this.apply(col("x").rollingMean(n, opts));
  }
  rollingSum(n: number, opts: RollingOptions = {}) {
    return this.apply(col("x").rollingSum(n, opts));
  }
  rollingMin(n: number, opts: RollingOptions = {}) {
    return this.apply(col("x").rollingMin(n, opts));
  }
  rollingMax(n: number, opts: RollingOptions = {}) {
    return this.apply(col("x").rollingMax(n, opts));
  }
  rollingStd(n: number, opts: RollingOptions = {}) {
    return this.apply(col("x").rollingStd(n, opts));
  }
  count() {
    return this.apply(col("x").count()).item() as number;
  }
  nullCount() {
    return this.length - this.count();
  }
  nUnique() {
    return this.apply(col("x").nUnique()).item() as number;
  }
  sum() {
    return this.apply(col("x").sum()).item() as number | bigint | null;
  }
  product() {
    return this.apply(col("x").product()).item() as number | bigint | null;
  }
  mean() {
    return this.apply(col("x").mean()).item() as number | Date | null;
  }
  min() {
    return this.apply(col("x").min()).item();
  }
  max() {
    return this.apply(col("x").max()).item();
  }
  median() {
    return this.apply(col("x").median()).item() as number | Date | null;
  }
  quantile(q: number, mode: Interpolation = "nearest") {
    return this.apply(col("x").quantile(q, mode)).item() as number | null;
  }
  std(ddof = 1) {
    return this.apply(col("x").std(ddof)).item() as number | null;
  }
  var(ddof = 1) {
    return this.apply(col("x").var(ddof)).item() as number | null;
  }
  any(ignoreNulls = true) {
    return this.apply(col("x").any(ignoreNulls)).item() as boolean | null;
  }
  all(ignoreNulls = true) {
    return this.apply(col("x").all(ignoreNulls)).item() as boolean | null;
  }
}
