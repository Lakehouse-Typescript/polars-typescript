import { type DescribeOptions, describe, summaryExpr } from "./summary.js";
import {
  type IpcWriteOptions,
  toArrow,
  writeIpc,
  intoArrowBatches,
} from "../io/arrow.js";
import { type ParquetWriteOptions, writeParquet } from "../io/parquet.js";
import {
  type Table,
  type Schema,
  type Value,
  type Row,
  type Columns,
  type Names,
  type DataType,
  checkInt,
  ShapeError,
  sameType,
  names,
} from "../core/types.js";
import {
  table,
  fromInput,
  rowAt,
  column,
  schemaOf,
  indexAt,
  take,
  slice,
  getColumns,
  groups,
} from "../core/table.js";
import { copy } from "../core/values.js";
import { type Expr, all, col, len, selectors } from "../expr/expr.js";
import { type Inputs, type IntoExpr, select } from "../expr/kernel.js";
import { Series, series, valuesOf } from "./series.js";
import * as ops from "./operations.js";
import {
  type GroupSpec,
  type DynamicOptions,
  aggregateGroups,
  groupSlice,
} from "./group.js";
import { type JoinOptions, type AsOfOptions, join, joinAsOf } from "./join.js";
import {
  type PivotOptions,
  type UnpivotOptions,
  type ExplodeOptions,
  pivot,
  unpivot,
  explode,
  unnest,
} from "./reshape.js";
import { LazyFrame } from "../lazy/lazy.js";
import type { CollectOptions } from "../lazy/plan.js";
import {
  type CsvWriteOptions,
  writeCsv,
  writeNdjson,
  writeJson,
} from "../io/text.js";
const storage = new WeakMap<DataFrame, Table>();
export function dataOf(df: DataFrame) {
  return storage.get(df)!;
}
export function frame(data: Table) {
  const df = new DataFrame();
  storage.set(df, data);
  return df;
}
export type FrameInput = Columns | readonly Readonly<Row>[] | readonly Series[];
export interface FrameOptions {
  schema?: Schema;
  strict?: boolean;
}
export class DataFrame implements Iterable<Row> {
  constructor(input: FrameInput = {}, options: FrameOptions = {}) {
    if (Array.isArray(input) && input[0] instanceof Series) {
      const data = table(
        (input as Series[]).map((s) => [s.name, valuesOf(s)] as const),
      );
      storage.set(
        this,
        options.schema
          ? ops.matchSchema(data, options.schema, options.strict)
          : data,
      );
    } else
      storage.set(
        this,
        fromInput(input as Columns | Row[], options.schema, options.strict),
      );
  }
  get height() {
    return dataOf(this).height;
  }
  get width() {
    return dataOf(this).columns.size;
  }
  get shape(): [number, number] {
    return [this.height, this.width];
  }
  get columns() {
    return [...dataOf(this).columns.keys()];
  }
  get schema() {
    return schemaOf(dataOf(this));
  }
  get dtypes() {
    return [...dataOf(this).columns.values()].map((c) => c.dtype);
  }
  isEmpty() {
    return this.height === 0;
  }
  getColumn(name: string) {
    return series(name, column(dataOf(this), name));
  }
  getColumns() {
    return this.columns.map((k) => this.getColumn(k));
  }
  toSeries(index = 0) {
    return this.getColumn(this.columns[indexAt(index, this.width)]);
  }
  row(index: number): Row {
    return rowAt(dataOf(this), indexAt(index, this.height));
  }
  item(row?: number, col?: string | number): Value {
    if (
      row === undefined &&
      col === undefined &&
      (this.height !== 1 || this.width !== 1)
    )
      throw new ShapeError("item() expects a 1x1 frame or coordinates");
    return (
      typeof col === "string" ? this.getColumn(col) : this.toSeries(col)
    ).get(row ?? 0);
  }
  *[Symbol.iterator]() {
    const data = dataOf(this);
    for (let i = 0; i < data.height; i++) yield rowAt(data, i);
  }
  iterRows() {
    return this[Symbol.iterator]();
  }
  rows() {
    return Array.from({ length: this.height }, (_, i) =>
      [...dataOf(this).columns.values()].map((c) => copy(c.values[i])),
    );
  }
  toRecords() {
    return [...this];
  }
  toDicts() {
    return this.toRecords();
  }
  toObject(): Record<string, Value[]> {
    return Object.fromEntries(
      this.getColumns().map((s) => [s.name, s.toArray()]),
    );
  }
  toJSON() {
    return this.toRecords();
  }
  toArrow() {
    return toArrow(this);
  }
  intoArrowBatches(options?: CollectOptions) {
    return intoArrowBatches(this, options);
  }
  writeIpc(options?: IpcWriteOptions) {
    return writeIpc(this, options);
  }
  writeParquet(options?: ParquetWriteOptions) {
    return writeParquet(this, options);
  }
  writeCsv(options?: CsvWriteOptions) {
    return writeCsv(this, options);
  }
  writeNdjson() {
    return writeNdjson(this);
  }
  writeJson() {
    return writeJson(this);
  }
  clone() {
    return frame(dataOf(this));
  }
  clear() {
    return this.head(0);
  }
  equals(
    other: DataFrame,
    options: { nullEqual?: boolean; checkDtype?: boolean } = {},
  ) {
    return (
      this.height === other.height &&
      this.width === other.width &&
      this.columns.every(
        (k, i) =>
          k === other.columns[i] &&
          this.getColumn(k).equals(other.getColumn(k), options),
      )
    );
  }
  select(...inputs: Inputs[]) {
    return frame(select(dataOf(this), inputs));
  }
  withColumns(...inputs: Inputs[]) {
    return frame(select(dataOf(this), inputs, true));
  }
  withColumn(expr: Expr | Series) {
    if (expr instanceof Series) {
      const cols = new Map(dataOf(this).columns);
      cols.set(expr.name, valuesOf(expr));
      return frame(
        table(cols, this.width || this.height ? this.height : expr.length),
      );
    }
    return this.withColumns(expr);
  }
  withRowIndex(name = "index", offset = 0) {
    return frame(ops.withIndex(dataOf(this), name, offset));
  }
  cast(schema: Schema, options: { strict?: boolean } = {}) {
    return frame(ops.matchSchema(dataOf(this), schema, options.strict));
  }
  filter(
    ...predicates: (
      Expr | readonly Expr[] | Series | readonly (boolean | null)[]
    )[]
  ) {
    if (predicates.length === 1) {
      const p = predicates[0];
      if (
        p instanceof Series ||
        (Array.isArray(p) &&
          p.every((x) => x === null || typeof x === "boolean"))
      ) {
        const mask =
          p instanceof Series ? p : new Series(p as (boolean | null)[]);
        if (mask.length !== this.height)
          throw new ShapeError("Boolean mask has the wrong length");
        if (mask.dtype !== "Boolean" && mask.dtype !== "Null")
          throw new ShapeError("Expected a boolean mask");
        return this.gather(
          mask.toArray().flatMap((x, i) => (x === true ? [i] : [])),
        );
      }
    }
    return frame(ops.filterBy(dataOf(this), predicates as Inputs[]));
  }
  sort(by: IntoExpr | readonly IntoExpr[], options?: ops.FrameSortOptions) {
    return frame(ops.sort(dataOf(this), by, options));
  }
  topK(k: number, by: IntoExpr | readonly IntoExpr[]) {
    return this.sort(by, { descending: true, nullsLast: true }).head(k);
  }
  bottomK(k: number, by: IntoExpr | readonly IntoExpr[]) {
    return this.sort(by, { nullsLast: true }).head(k);
  }
  shift(n = 1, fillValue: Value = null) {
    return this.select(all().shift(n, fillValue));
  }
  *iterSlices(n = 10000): Generator<DataFrame> {
    checkInt(n, "n", 1);
    for (let i = 0; i < this.height; i += n) yield this.slice(i, n);
  }
  gather(indices: readonly number[]) {
    return frame(
      take(
        dataOf(this),
        indices.map((i) => indexAt(i, this.height)),
      ),
    );
  }
  slice(offset: number, length?: number) {
    return frame(slice(dataOf(this), offset, length));
  }
  head(n = 5) {
    return this.slice(0, n);
  }
  limit(n = 5) {
    return this.head(n);
  }
  tail(n = 5) {
    return this.slice(-checkInt(n, "n"), n);
  }
  reverse() {
    return this.gather(
      Array.from({ length: this.height }, (_, i) => this.height - i - 1),
    );
  }
  drop(...fields: Names[]) {
    return frame(ops.drop(dataOf(this), fields));
  }
  rename(mapping: Readonly<Record<string, string>>) {
    return frame(ops.rename(dataOf(this), mapping));
  }
  unique(options?: ops.UniqueOptions) {
    return frame(ops.unique(dataOf(this), options));
  }
  private partitions(fields: Names) {
    return groups(getColumns(dataOf(this), names(fields)), this.height);
  }
  partitionBy(
    fields: Names,
    options: { includeKey?: boolean } = {},
  ): DataFrame[] {
    const data = dataOf(
      options.includeKey === false ? this.drop(fields) : this,
    );
    return [...this.partitions(fields).values()].map((rows) =>
      frame(take(data, rows)),
    );
  }
  nUnique(subset: Names = this.columns) {
    return this.partitions(subset).size;
  }
  isDuplicated() {
    const mask = Array(this.height).fill(false);
    for (const rows of this.partitions(this.columns).values())
      if (rows.length > 1) for (const i of rows) mask[i] = true;
    return new Series("is_duplicated", mask, "Boolean");
  }
  isUnique() {
    return this.isDuplicated().not().rename("is_unique");
  }
  dropNulls(subset?: Names) {
    return frame(ops.dropMissing(dataOf(this), subset));
  }
  dropNans(subset?: Names) {
    return frame(ops.dropMissing(dataOf(this), subset, true));
  }
  fillNull(value: Value) {
    const t = new Series([value]).dtype;
    return this.withColumns(
      this.columns
        .filter((k) => compatible(this.schema[k], t))
        .map((k) => col(k).fillNull(value)),
    );
  }
  fillNan(value: Value) {
    return this.withColumns(
      this.columns
        .filter((k) => this.schema[k] === "Float64")
        .map((k) => col(k).fillNan(value)),
    );
  }
  describe(options: DescribeOptions = {}) {
    return frame(describe(dataOf(this), options));
  }
  nullCount() {
    return this.select(all().nullCount());
  }
  count() {
    return this.select(all().count());
  }
  sum() {
    return this.select(summaryExpr("sum"));
  }
  mean() {
    return this.select(summaryExpr("mean"));
  }
  min() {
    return this.select(all().min());
  }
  max() {
    return this.select(all().max());
  }
  median() {
    return this.select(summaryExpr("median"));
  }
  std(ddof = 1) {
    return this.select(summaryExpr("std", ddof));
  }
  var(ddof = 1) {
    return this.select(summaryExpr("var", ddof));
  }
  groupBy(...keys: Inputs[]) {
    return new GroupBy(dataOf(this), { keys });
  }
  groupByDynamic(index: string, options: DynamicOptions) {
    return new GroupBy(dataOf(this), { index, options });
  }
  join(other: DataFrame, options: JoinOptions) {
    return frame(join(dataOf(this), dataOf(other), options));
  }
  joinAsOf(other: DataFrame, options: AsOfOptions) {
    return frame(joinAsOf(dataOf(this), dataOf(other), options));
  }
  explode(fields: Names, options?: ExplodeOptions) {
    return frame(explode(dataOf(this), fields, options));
  }
  unnest(fields: Names) {
    return frame(unnest(dataOf(this), fields));
  }
  pivot(options: PivotOptions) {
    return frame(pivot(dataOf(this), options));
  }
  unpivot(options?: UnpivotOptions) {
    return frame(unpivot(dataOf(this), options));
  }
  vstack(other: DataFrame) {
    return concat([this, other]);
  }
  hstack(other: DataFrame | readonly Series[]) {
    const right = other instanceof DataFrame ? other : new DataFrame(other);
    if (this.height !== right.height)
      throw new ShapeError("hstack requires equal heights");
    return concat([this, right], { how: "horizontal" });
  }
  pipe<T>(fn: (df: this) => T): T {
    return fn(this);
  }
  lazy(): LazyFrame {
    return new LazyFrame(this);
  }
}
function compatible(a: DataType, b: DataType) {
  return (
    a === "Null" ||
    b === "Null" ||
    sameType(a, b) ||
    (a === "Float64" && b === "Int32")
  );
}
export class GroupBy {
  constructor(
    private readonly data: Table,
    private readonly spec: GroupSpec,
  ) {}
  agg(...inputs: Inputs[]) {
    return frame(aggregateGroups(this.data, this.spec, inputs));
  }
  len(name = "len") {
    return this.agg(len().alias(name));
  }
  sum() {
    return this.agg(selectors.numeric().sum());
  }
  mean() {
    return this.agg(selectors.numeric().mean());
  }
  min() {
    return this.agg(all().min());
  }
  max() {
    return this.agg(all().max());
  }
  first() {
    return this.agg(all().first());
  }
  last() {
    return this.agg(all().last());
  }
  head(n = 5) {
    return frame(groupSlice(this.data, this.spec, n, false));
  }
  tail(n = 5) {
    return frame(groupSlice(this.data, this.spec, n, true));
  }
}
export function concat(
  frames: readonly DataFrame[],
  options?: ops.ConcatOptions,
) {
  return frame(ops.concatenate(frames.map(dataOf), options));
}
export function fromRecords(
  rows: readonly Readonly<Row>[],
  options?: FrameOptions,
) {
  return new DataFrame(rows, options);
}
export function fromDict(columns: Columns, options?: FrameOptions) {
  return new DataFrame(columns, options);
}
