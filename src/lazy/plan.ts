import {
  type Table,
  type Schema,
  type DataType,
  uniqueNames,
  checkInt,
  ShapeError,
  sameType,
  SchemaError,
} from "../core/types.js";
import { schemaOf, table, slice, project } from "../core/table.js";
import {
  type Inputs,
  type Kernel,
  expand,
  projection,
  expectType,
} from "../expr/kernel.js";
import { filter, concatenate } from "../frame/operations.js";
import type { ParquetFilter } from "parquet-typescript";
import { type GroupSpec, aggregateGroups } from "../frame/group.js";
import { streamingReduction } from "./reduce.js";
export type Step =
  | { kind: "AGGREGATE"; spec: GroupSpec; inputs: Inputs[] }
  | { kind: "SELECT" | "WITH_COLUMNS" | "FILTER"; inputs: Inputs[] }
  | { kind: "SLICE"; offset: number; length?: number }
  | {
      kind: "GLOBAL";
      label: string;
      infer?: (data: Table) => Promise<Table>;
      apply: (data: Table) => Table;
      asyncApply?: (data: Table, options: CollectOptions) => Promise<Table>;
    };
export interface CollectOptions {
  batchSize?: number;
  signal?: AbortSignal;
  optimized?: boolean;
}
export interface ReadRequest extends CollectOptions {
  columns?: string[];
  limit?: number;
  predicate?: ParquetFilter;
}
export interface Source {
  open?: (
    options: CollectOptions,
  ) => Promise<{ source: Source; close: () => Promise<void> }>;
  label: string;
  schema?: Schema;
  getSchema?: (signal?: AbortSignal) => Promise<Schema>;
  sync?: () => Table;
  read?: (request: ReadRequest) => AsyncIterable<Table>;
  pushFilter?: boolean;
}
export function execute(data: Table, step: Step): Table {
  if (step.kind === "AGGREGATE")
    return aggregateGroups(data, step.spec, step.inputs);
  if (step.kind === "GLOBAL") return step.apply(data);
  if (step.kind === "SLICE") return slice(data, step.offset, step.length);
  const ks = expand(step.inputs, schemaOf(data));
  if (step.kind === "FILTER") return filter(data, ks);
  return projection(data, ks, step.kind === "WITH_COLUMNS");
}
export function executeAll(
  data: Table,
  steps: readonly Step[],
  signal?: AbortSignal,
) {
  for (const step of steps) {
    signal?.throwIfAborted();
    data = execute(data, step);
  }
  return data;
}
interface Local {
  kind: Step["kind"];
  ks: Kernel[];
  run: (data: Table) => Table;
  done?: () => boolean;
}
function getLocal(step: Step, schema: Schema): Local | undefined {
  if (step.kind === "GLOBAL" || step.kind === "AGGREGATE") return;
  if (step.kind === "SLICE") {
    if (step.offset < 0) return;
    let skip = step.offset,
      remaining = step.length;
    return {
      kind: step.kind,
      ks: [],
      done: () => remaining === 0,
      run: (data) => {
        const result = slice(data, skip, remaining);
        skip = Math.max(0, skip - data.height);
        if (remaining !== undefined) remaining -= result.height;
        return result;
      },
    };
  }
  const ks = expand(step.inputs, schema);
  if (ks.some((k) => !k.local)) return;
  if (step.kind === "FILTER") {
    for (const k of ks) expectType(k.dtype, ["Boolean"], "filter");
    return { kind: step.kind, ks, run: (data) => filter(data, ks) };
  }
  uniqueNames(ks.map((k) => k.name));
  if (step.kind === "SELECT" && ks.every((k) => k.scalar)) return;
  return {
    kind: step.kind,
    ks,
    run: (data) => projection(data, ks, step.kind === "WITH_COLUMNS"),
  };
}
export function prepare(
  source: Source,
  schema: Schema | undefined,
  steps: readonly Step[],
  options: CollectOptions,
) {
  const request: ReadRequest = { ...options };
  const prefix: Local[] = [];
  let current = schema,
    canLimit = true,
    canFilter = !!source.pushFilter;
  if (current && options.optimized !== false)
    for (const step of steps) {
      const local = getLocal(step, current);
      if (!local) break;
      if (step.kind === "SLICE" && step.length !== undefined && canLimit) {
        request.limit = Math.min(
          request.limit ?? Infinity,
          step.offset + step.length,
        );
      }
      if (step.kind === "FILTER") {
        if (
          canFilter &&
          local.ks.length &&
          local.ks.every((k) => k.predicate)
        ) {
          const preds = local.ks.map((k) => k.predicate!);
          request.predicate =
            preds.length === 1 ? preds[0] : { op: "and", predicates: preds };
        }
        canLimit = false;
      }
      if (step.kind === "SLICE") canLimit = false;
      canFilter = false;
      if (step.kind === "SELECT" || step.kind === "WITH_COLUMNS") {
        const fields: Map<string, DataType> = new Map<string, DataType>(
          step.kind === "WITH_COLUMNS" ? Object.entries(current) : [],
        );
        for (const k of local.ks) fields.set(k.name, k.dtype);
        current = Object.fromEntries(fields);
      }
      prefix.push(local);
    }
  const barrier = steps[prefix.length];
  const reducer =
    current &&
    options.optimized !== false &&
    (barrier?.kind === "SELECT" || barrier?.kind === "AGGREGATE")
      ? streamingReduction(
          current,
          barrier.inputs,
          barrier.kind === "AGGREGATE" ? barrier.spec : undefined,
        )
      : undefined;
  if (schema && current && (prefix.length || reducer)) {
    const required = new Set(reducer?.deps ?? Object.keys(current));
    for (const stage of prefix.slice().reverse()) {
      if (stage.kind === "SELECT") required.clear();
      // A replaced column keeps its original position in the input order.
      for (const k of stage.ks) for (const dep of k.deps) required.add(dep);
    }
    const fields = Object.keys(schema).filter((k) => required.has(k));
    if (fields.length && fields.length < Object.keys(schema).length)
      request.columns = fields;
  }
  return {
    request,
    prefix,
    reducer,
    rest: steps.slice(prefix.length + (reducer ? 1 : 0)),
  };
}
export function empty(schema: Schema): Table {
  return table(
    Object.entries(schema).map(
      ([name, dtype]) => [name, { dtype, values: [] }] as const,
    ),
  );
}
export async function inspect(source: Source): Promise<Schema> {
  if (source.schema) return source.schema;
  if (source.getSchema) return source.getSchema();
  if (source.open) {
    const handle = await source.open({});
    try {
      return await inspect(handle.source);
    } finally {
      await handle.close();
    }
  }
  if (source.sync) return schemaOf(source.sync());
  for await (const batch of read(source, {})) return schemaOf(batch);
  return {};
}
export async function plannedSchema(source: Source, steps: readonly Step[]) {
  let data = empty(await inspect(source));
  for (const step of steps) {
    if (step.kind === "SELECT" || step.kind === "WITH_COLUMNS") {
      const ks = expand(step.inputs, schemaOf(data));
      uniqueNames(ks.map((k) => k.name));
      const columns = new Map(step.kind === "WITH_COLUMNS" ? data.columns : []);
      for (const k of ks) columns.set(k.name, { dtype: k.dtype, values: [] });
      data = table(columns);
    } else {
      data =
        step.kind === "GLOBAL" && step.infer
          ? await step.infer(data)
          : execute(data, step);
    }
  }
  return schemaOf(data);
}
function* split(data: Table, size: number) {
  if (!data.height) yield data;
  for (let i = 0; i < data.height; i += size) yield slice(data, i, size);
}
async function* read(source: Source, request: ReadRequest) {
  if (source.read) {
    yield* source.read(request);
    return;
  }
  let data = source.sync!();
  if (request.columns) data = project(data, request.columns);
  if (request.limit !== undefined) data = slice(data, 0, request.limit);
  yield* split(data, request.batchSize ?? 8192);
}
function checkSchema(data: Table, schema: Schema) {
  if (data.columns.size !== Object.keys(schema).length)
    throw new ShapeError("Batch width differs from scan schema");
  for (const [name, c] of data.columns)
    if (!Object.hasOwn(schema, name) || !sameType(c.dtype, schema[name]))
      throw new SchemaError(`Batch column "${name}" differs from scan schema`);
}
export async function* batches(
  source: Source,
  steps: readonly Step[],
  options: CollectOptions,
): AsyncGenerator<Table> {
  const size = checkInt(options.batchSize ?? 8192, "batchSize", 1);
  options.signal?.throwIfAborted();
  if (source.open) {
    const handle = await source.open(options);
    try {
      yield* batches(handle.source, steps, options);
    } finally {
      await handle.close();
    }
    return;
  }
  if (!source.schema && !source.getSchema && source.sync) {
    const data = source.sync();
    yield* batches(
      { label: source.label, schema: schemaOf(data), sync: () => data },
      steps,
      options,
    );
    return;
  }
  const schema = source.schema ?? (await source.getSchema?.(options.signal));
  const { request, prefix, rest, reducer } = prepare(
    source,
    schema,
    steps,
    options,
  );
  const inputSchema =
    schema && request.columns
      ? Object.fromEntries(request.columns.map((k) => [k, schema[k]]))
      : schema;
  const buffered: Table[] = [];
  let seen = false,
    emitted = false;
  let emptyOutput: Table | undefined;
  function apply(data: Table) {
    if (inputSchema) checkSchema(data, inputSchema);
    for (const stage of prefix) data = stage.run(data);
    return data;
  }
  if (request.limit !== 0 || !inputSchema) {
    for await (const data of read(source, request)) {
      options.signal?.throwIfAborted();
      seen = true;
      const batch = apply(data);
      if (!batch.height) emptyOutput = batch;
      if (reducer) reducer.add(batch);
      else if (rest.length) {
        if (batch.height || !buffered.length) buffered.push(batch);
      } else if (batch.height) {
        emitted = true;
        yield* split(batch, size);
      }
      if (prefix.some((stage) => stage.done?.())) break;
    }
  }
  options.signal?.throwIfAborted();
  if (reducer) buffered.push(reducer.finish());
  else if (!seen || (!emitted && !rest.length)) {
    const data =
      emptyOutput ?? (inputSchema ? apply(empty(inputSchema)) : table([]));
    if (!rest.length) {
      yield data;
      return;
    }
    buffered.push(data);
  }
  if (!rest.length && !reducer) return;
  let result = buffered.length === 1 ? buffered[0] : concatenate(buffered);
  for (const step of rest) {
    options.signal?.throwIfAborted();
    result =
      step.kind === "GLOBAL" && step.asyncApply
        ? await step.asyncApply(result, options)
        : execute(result, step);
  }
  yield* split(result, size);
}
export async function collect(
  source: Source,
  steps: readonly Step[],
  options: CollectOptions,
) {
  const chunks: Table[] = [];
  for await (const batch of batches(source, steps, options)) chunks.push(batch);
  return chunks.length === 1 ? chunks[0] : concatenate(chunks);
}
