import { intoArrowBatches } from "../io/arrow.js";
import { summaryExpr } from "../frame/summary.js";
import {
  type Table,
  type Schema,
  type Names,
  type Value,
  checkInt,
  InvalidOperationError,
} from "../core/types.js";
import { schemaOf, project, slice } from "../core/table.js";
import { type Inputs, type IntoExpr } from "../expr/kernel.js";
import { type Expr, all, len, selectors } from "../expr/expr.js";
import {
  DataFrame,
  type FrameInput,
  type FrameOptions,
  dataOf,
  frame,
} from "../frame/frame.js";
import {
  type GroupSpec,
  type DynamicOptions,
  groupSlice,
} from "../frame/group.js";
import {
  type AsOfOptions,
  type JoinOptions,
  join,
  joinAsOf,
} from "../frame/join.js";
import * as ops from "../frame/operations.js";
import {
  type ExplodeOptions,
  type UnpivotOptions,
  explode,
  unnest,
  unpivot,
} from "../frame/reshape.js";
import {
  type CsvReadOptions,
  type TextInput,
  readCsv,
  readNdjson,
} from "../io/text.js";
import {
  type Source,
  type Step,
  type CollectOptions,
  prepare,
  batches,
  collect,
  executeAll,
  empty,
  inspect,
  plannedSchema,
} from "./plan.js";
interface Plan {
  source: Source;
  steps: readonly Step[];
}
const plans = new WeakMap<LazyFrame, Plan>();
export function lazy(source: Source, steps: readonly Step[] = []) {
  const lf = new LazyFrame();
  plans.set(lf, { source, steps });
  return lf;
}
function append(lf: LazyFrame, step: Step) {
  const { source, steps } = plans.get(lf)!;
  return lazy(source, [...steps, step]);
}
function global(
  lf: LazyFrame,
  label: string,
  apply: (data: Table) => Table,
  asyncApply?: (data: Table, options: CollectOptions) => Promise<Table>,
) {
  return append(lf, { kind: "GLOBAL", label, apply, asyncApply });
}
export class LazyFrame {
  constructor(input: DataFrame | FrameInput = {}, options?: FrameOptions) {
    const data = dataOf(
      input instanceof DataFrame ? input : new DataFrame(input, options),
    );
    plans.set(this, {
      source: { label: "DATAFRAME", schema: schemaOf(data), sync: () => data },
      steps: [],
    });
  }
  select(...inputs: Inputs[]) {
    return append(this, { kind: "SELECT", inputs });
  }
  withColumns(...inputs: Inputs[]) {
    return append(this, { kind: "WITH_COLUMNS", inputs });
  }
  withColumn(input: Expr) {
    return this.withColumns(input);
  }
  filter(...inputs: (Expr | readonly Expr[])[]) {
    return append(this, { kind: "FILTER", inputs });
  }
  slice(offset: number, length?: number) {
    checkInt(offset, "offset", Number.MIN_SAFE_INTEGER);
    if (length !== undefined) checkInt(length, "length");
    return append(this, { kind: "SLICE", offset, length });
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
  withRowIndex(name = "index", offset = 0) {
    return global(this, "ROW INDEX", (data) =>
      ops.withIndex(data, name, offset),
    );
  }
  sort(by: IntoExpr | readonly IntoExpr[], opts?: ops.FrameSortOptions) {
    return global(this, "SORT", (data) => ops.sort(data, by, opts));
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
  reverse() {
    return global(this, "REVERSE", (data) => dataOf(frame(data).reverse()));
  }
  unique(opts?: ops.UniqueOptions) {
    return global(this, "UNIQUE", (data) => ops.unique(data, opts));
  }
  drop(...fields: Names[]) {
    return global(this, "DROP", (data) => ops.drop(data, fields));
  }
  rename(mapping: Readonly<Record<string, string>>) {
    return global(this, "RENAME", (data) => ops.rename(data, mapping));
  }
  dropNulls(subset?: Names) {
    return global(this, "DROP NULLS", (data) => ops.dropMissing(data, subset));
  }
  dropNans(subset?: Names) {
    return global(this, "DROP NANS", (data) =>
      ops.dropMissing(data, subset, true),
    );
  }
  fillNull(value: Value) {
    return global(this, "FILL NULL", (data) =>
      dataOf(frame(data).fillNull(value)),
    );
  }
  fillNan(value: Value) {
    return global(this, "FILL NAN", (data) =>
      dataOf(frame(data).fillNan(value)),
    );
  }
  cast(schema: Schema, options: { strict?: boolean } = {}) {
    return global(this, "CAST", (data) =>
      ops.matchSchema(data, schema, options.strict),
    );
  }
  groupBy(...keys: Inputs[]) {
    return new LazyGroupBy(this, { keys });
  }
  groupByDynamic(index: string, options: DynamicOptions) {
    return new LazyGroupBy(this, { index, options });
  }
  private joined(
    other: LazyFrame | DataFrame,
    label: string,
    apply: (a: Table, b: Table) => Table,
  ) {
    const right = other instanceof DataFrame ? other.lazy() : other;
    return append(this, {
      kind: "GLOBAL",
      label,
      apply: (a) => apply(a, dataOf(right.collectSync())),
      asyncApply: async (a, opts) =>
        apply(a, dataOf(await right.collect(opts))),
      infer: async (a) => apply(a, empty(await right.collectSchema())),
    });
  }
  join(other: LazyFrame | DataFrame, opts: JoinOptions) {
    return this.joined(
      other,
      (opts.how ?? "inner").toUpperCase() + " JOIN",
      (a, b) => join(a, b, opts),
    );
  }
  joinAsOf(other: LazyFrame | DataFrame, opts: AsOfOptions) {
    return this.joined(other, "ASOF JOIN", (a, b) => joinAsOf(a, b, opts));
  }
  explode(fields: Names, options?: ExplodeOptions) {
    return global(this, "EXPLODE", (data) => explode(data, fields, options));
  }
  unnest(fields: Names) {
    return global(this, "UNNEST", (data) => unnest(data, fields));
  }
  unpivot(opts?: UnpivotOptions) {
    return global(this, "UNPIVOT", (data) => unpivot(data, opts));
  }
  count() {
    return this.select(all().count());
  }
  nullCount() {
    return this.select(all().nullCount());
  }
  sum() {
    return this.select(summaryExpr("sum"));
  }
  mean() {
    return this.select(summaryExpr("mean"));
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
  min() {
    return this.select(all().min());
  }
  max() {
    return this.select(all().max());
  }
  pipe<T>(fn: (lf: this) => T): T {
    return fn(this);
  }
  collectSync(): DataFrame {
    const { source, steps } = plans.get(this)!;
    if (!source.sync)
      throw new InvalidOperationError(
        "Use await collect() for asynchronous sources",
      );
    return frame(executeAll(source.sync(), steps));
  }
  async collect(options: CollectOptions = {}): Promise<DataFrame> {
    const { source, steps } = plans.get(this)!;

    return frame(await collect(source, steps, options));
  }
  async *collectBatches(
    options: CollectOptions = {},
  ): AsyncGenerator<DataFrame> {
    const { source, steps } = plans.get(this)!;
    for await (const data of batches(source, steps, options)) yield frame(data);
  }
  intoArrowBatches(options?: CollectOptions) {
    return intoArrowBatches(this, options);
  }
  async collectSchema(): Promise<Schema> {
    const { source, steps } = plans.get(this)!;
    return plannedSchema(source, steps);
  }
  explain(options: { optimized?: boolean } = {}) {
    return this.describe(options);
  }
  async explainAsync(options: { optimized?: boolean } = {}) {
    return this.describe(options, await inspect(plans.get(this)!.source));
  }
  private describe(options: { optimized?: boolean }, schema?: Schema) {
    const { source, steps } = plans.get(this)!;
    const { request, prefix, reducer } = prepare(
      source,
      schema ?? source.schema,
      steps,
      options,
    );
    const scan = [source.label];
    if (request.columns) scan.push("PROJECT " + request.columns.join(", "));
    if (request.predicate) scan.push("PREDICATE " + request.predicate.op);
    if (request.limit !== undefined) scan.push("LIMIT " + request.limit);
    return [
      scan.join(" | "),
      ...steps.map((step, i) => {
        const label =
          step.kind === "GLOBAL"
            ? step.label
            : step.kind === "SLICE"
              ? `SLICE ${step.offset} ${step.length ?? ""}`
              : step.kind;
        const details = prefix[i]?.ks.map((k) => k.name).join(", ");
        return (
          "  " +
          label +
          (details ? " [" + details + "]" : "") +
          (i < prefix.length
            ? " (batch)"
            : reducer && i === prefix.length
              ? " (streaming aggregate)"
              : "")
        );
      }),
    ].join("\n");
  }
}
export class LazyGroupBy {
  constructor(
    private readonly lf: LazyFrame,
    private readonly spec: GroupSpec,
  ) {}
  agg(...inputs: Inputs[]) {
    return append(this.lf, { kind: "AGGREGATE", spec: this.spec, inputs });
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
    return global(this.lf, "GROUP HEAD", (data) =>
      groupSlice(data, this.spec, n, false),
    );
  }
  tail(n = 5) {
    return global(this.lf, "GROUP TAIL", (data) =>
      groupSlice(data, this.spec, n, true),
    );
  }
}
export function scanCsv(input: TextInput, opts?: CsvReadOptions) {
  return lazy({ label: "CSV SCAN", sync: () => dataOf(readCsv(input, opts)) });
}
export function scanNdjson(input: TextInput, opts?: FrameOptions) {
  return lazy({
    label: "NDJSON SCAN",
    sync: () => dataOf(readNdjson(input, opts)),
  });
}
export function scanBatches(
  schema: Schema,
  factory: (
    signal?: AbortSignal,
  ) => AsyncIterable<DataFrame> | Iterable<DataFrame>,
) {
  return lazy({
    label: "BATCH SCAN",
    schema,
    async *read(req) {
      let remaining = req.limit;
      for await (const df of factory(req.signal)) {
        req.signal?.throwIfAborted();
        let data = dataOf(df);
        if (req.columns) data = project(data, req.columns);
        if (remaining !== undefined) {
          data = slice(data, 0, remaining);
          remaining -= data.height;
        }
        yield data;
        if (remaining === 0) break;
      }
    },
  });
}
export function collectAll(
  queries: readonly LazyFrame[],
  options?: CollectOptions,
) {
  return Promise.all(queries.map((q) => q.collect(options)));
}
