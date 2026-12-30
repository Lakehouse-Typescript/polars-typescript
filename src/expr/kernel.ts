import {
  type Value,
  type DataType,
  type Table,
  type Schema,
  type Column,
  ShapeError,
  ColumnNotFoundError,
  InvalidOperationError,
  uniqueNames,
} from "../core/types.js";
import { column, schemaOf, table } from "../core/table.js";
import type { ParquetFilter } from "parquet-typescript";
export type Vector = readonly Value[];
export interface Kernel {
  readonly name: string;
  readonly dtype: DataType;
  readonly scalar: boolean;
  readonly local: boolean;
  readonly deps: readonly string[];
  readonly run: (ctx: Context) => Vector;
  readonly direct?: string;
  readonly literal?: Value;
  readonly predicate?: ParquetFilter;
  readonly reduction?: import("../lazy/reduce.js").Reduction;
}
export type Resolve = (
  schema: Schema,
  exclude: ReadonlySet<string>,
) => Kernel[];
export interface Expression {
  readonly resolve: Resolve;
}
export type IntoExpr = Expression | string;
export type Inputs = IntoExpr | readonly IntoExpr[];
export type OutputType = DataType | ((input: DataType) => DataType);
export function context(data: Table, rows?: readonly number[]): Context {
  return new Context(data, rows);
}
export class Context {
  readonly height: number;
  private readonly cache = new Map<string, Vector>();
  constructor(
    readonly data: Table,
    readonly rows?: readonly number[],
  ) {
    this.height = rows?.length ?? data.height;
  }
  read(name: string): Vector {
    const values = column(this.data, name).values;
    if (!this.rows) return values;
    const cached = this.cache.get(name);
    if (cached) return cached;
    const result = this.rows.map((i) => values[i]);
    this.cache.set(name, result);
    return result;
  }
  subset(indices: readonly number[]): Context {
    const rows = this.rows;
    return context(this.data, rows ? indices.map((i) => rows[i]) : indices);
  }
}
export function field(name: string, schema: Schema): Kernel {
  if (!Object.hasOwn(schema, name))
    throw new ColumnNotFoundError(
      `Column "${name}" not found. Available columns: ${Object.keys(schema).join(", ")}`,
    );
  return {
    name,
    dtype: schema[name],
    scalar: false,
    local: true,
    deps: [name],
    direct: name,
    run: (ctx) => ctx.read(name),
  };
}
export function resolve(
  input: IntoExpr,
  schema: Schema,
  exclude: ReadonlySet<string> = new Set(),
): Kernel[] {
  if (typeof input === "string") return [field(input, schema)];
  return input.resolve(schema, exclude);
}
export function expand(
  inputs: readonly Inputs[],
  schema: Schema,
  exclude?: ReadonlySet<string>,
) {
  const list = inputs.flatMap((input) =>
    Array.isArray(input) ? input : [input],
  );
  return list.flatMap((input) => resolve(input, schema, exclude));
}
export function one(input: IntoExpr, schema: Schema): Kernel {
  const ks = resolve(input, schema);
  if (ks.length !== 1) throw new ShapeError("Expected one expression");
  return ks[0];
}
export function derive(
  inputs: readonly Kernel[],
  dtype: DataType,
  run: Kernel["run"],
  flags: Partial<Pick<Kernel, "name" | "scalar" | "local" | "predicate">> = {},
): Kernel {
  return {
    name: inputs[0]?.name ?? "literal",
    dtype,
    scalar: inputs.every((k) => k.scalar),
    local: inputs.every((k) => k.local),
    deps: [...new Set(inputs.flatMap((k) => k.deps))],
    run,
    ...flags,
  };
}
export function align(
  kernels: readonly Kernel[],
  ctx: Context,
  length?: number,
) {
  const vectors = kernels.map((k) => k.run(ctx));
  for (let i = 0; i < kernels.length; i++)
    if (!kernels[i].scalar) {
      length ??= vectors[i].length;
      if (length !== vectors[i].length)
        throw new ShapeError(
          `Expression "${kernels[i].name}" produced ${vectors[i].length} values, expected ${length}`,
        );
    }
  return { vectors, length: length ?? 1 };
}
export function materialize(
  kernel: Kernel,
  ctx: Context,
  length: number,
): Vector {
  const values = kernel.run(ctx);
  if (kernel.scalar) return Array(length).fill(values[0]);
  if (values.length !== length)
    throw new ShapeError(
      `Expected ${length} values, received ${values.length}`,
    );
  return values;
}
export function projection(
  data: Table,
  kernels: readonly Kernel[],
  append = false,
): Table {
  uniqueNames(kernels.map((k) => k.name));
  if (!kernels.length) return append ? data : table([]);
  const base = new Map<string, Column>(append ? data.columns : []);
  const { vectors, length } = align(
    kernels,
    context(data),
    append ? data.height : undefined,
  );
  kernels.forEach((k, i) =>
    base.set(k.name, {
      dtype: k.dtype,
      values: k.scalar ? Array(length).fill(vectors[i][0]) : vectors[i],
    }),
  );
  return table(base, length);
}
export function select(data: Table, inputs: readonly Inputs[], append = false) {
  return projection(data, expand(inputs, schemaOf(data)), append);
}
export function combine(
  inputs: readonly Expression[],
  build: (ks: Kernel[]) => Kernel,
): Resolve {
  return (schema, exclude) => {
    const all = inputs.map((expr) => expr.resolve(schema, exclude));
    if (all.some((ks) => !ks.length)) return [];
    const n = Math.max(1, ...all.map((ks) => ks.length));
    if (all.some((ks) => ks.length !== 1 && ks.length !== n))
      throw new ShapeError("Expression widths must agree");
    return Array.from({ length: n }, (_, i) =>
      build(all.map((ks) => ks[ks.length === 1 ? 0 : i])),
    );
  };
}
export function elementwise(
  ks: readonly Kernel[],
  dtype: DataType,
  fn: (...args: Value[]) => Value,
  flags?: Partial<Pick<Kernel, "name" | "predicate">>,
): Kernel {
  return derive(
    ks,
    dtype,
    (ctx) => {
      const { vectors, length } = align(ks, ctx);
      const result = new Array<Value>(length);
      if (ks.length === 2) {
        const [a, b] = vectors;
        const first = ks[0].scalar,
          second = ks[1].scalar;
        for (let i = 0; i < length; i++)
          result[i] = fn(a[first ? 0 : i], b[second ? 0 : i]);
      } else
        for (let i = 0; i < length; i++)
          result[i] = fn(...vectors.map((v, j) => v[ks[j].scalar ? 0 : i]));
      return result;
    },
    flags,
  );
}
export function expectType(
  t: DataType,
  allowed: readonly DataType[],
  op: string,
) {
  if (t !== "Null" && !allowed.includes(t))
    throw new InvalidOperationError(
      `${op} needs ${allowed.join(" or ")} input`,
    );
}
