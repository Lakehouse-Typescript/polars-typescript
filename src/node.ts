import { createReadStream, createWriteStream } from "node:fs";
import { open, mkdtemp, rename, rm } from "node:fs/promises";
import { join, dirname, basename } from "node:path";
import { pipeline } from "node:stream/promises";
import { DataFrame, type FrameOptions, dataOf } from "./frame/frame.js";
import { lazy, type LazyFrame } from "./lazy/lazy.js";
import { type CollectOptions } from "./lazy/plan.js";
import {
  type CsvReadOptions,
  type CsvWriteOptions,
  readCsv,
  parseRecord,
  writeCsv,
  writeNdjson,
} from "./io/text.js";
import {
  type ParquetReadOptions,
  type ParquetWriteOptions,
  parquetSource,
  writeParquetStream,
} from "./io/parquet.js";
import { type Row, checkInt, ComputeError, SchemaError } from "./core/types.js";
import { project, slice } from "./core/table.js";
export function scanParquetFile(
  path: string,
  options: ParquetReadOptions = {},
): LazyFrame {
  return lazy({
    label: "PARQUET FILE SCAN",
    pushFilter: options.limit === undefined,
    async open() {
      const handle = await open(path, "r");
      try {
        const { size } = await handle.stat();
        const source = parquetSource(
          {
            size,
            async read(offset, length, signal) {
              const bytes = new Uint8Array(length);
              let done = 0;
              while (done < length) {
                signal?.throwIfAborted();
                const { bytesRead } = await handle.read(
                  bytes,
                  done,
                  length - done,
                  offset + done,
                );
                if (!bytesRead)
                  throw new ComputeError("Unexpected end of Parquet file");
                done += bytesRead;
              }
              return bytes;
            },
          },
          options,
        );
        return { source, close: () => handle.close() };
      } catch (error) {
        await handle.close();
        throw error;
      }
    },
  });
}
export function readParquetFile(path: string, options?: ParquetReadOptions) {
  return scanParquetFile(path, options).collect({ signal: options?.signal });
}
async function* records(path: string, quote: string, signal?: AbortSignal) {
  const stream = createReadStream(path, { encoding: "utf8", signal });
  let quoted = false,
    pending = "",
    skipLf = false;
  for await (const chunk of stream) {
    let start = skipLf && chunk[0] === "\n" ? 1 : 0;
    skipLf = false;
    for (let i = start; i < chunk.length; i++) {
      const c = chunk[i];
      if (c === quote) quoted = !quoted;
      if (quoted || (c !== "\r" && c !== "\n")) continue;
      yield pending + chunk.slice(start, i) + "\n";
      pending = "";
      if (c === "\r") {
        if (chunk[i + 1] === "\n") i++;
        else if (i + 1 === chunk.length) skipLf = true;
      }
      start = i + 1;
    }
    pending += chunk.slice(start);
  }
  if (pending) yield pending;
}
export function scanCsvFile(
  path: string,
  opts: CsvReadOptions = {},
): LazyFrame {
  return lazy({
    label: "CSV FILE SCAN",
    async open(options) {
      const lines = records(path, opts.quoteChar ?? '"', options.signal);
      const close = async () => {
        await lines.return(undefined);
      };
      try {
        const skip = checkInt(opts.skipRows ?? 0, "skipRows");
        for (let i = 0; i < skip; i++) await lines.next();
        const header =
          opts.hasHeader === false ? "" : ((await lines.next()).value ?? "");
        const max =
          opts.nRows === undefined ? Infinity : checkInt(opts.nRows, "nRows");
        const sampleRows =
          opts.inferSchemaLength === null
            ? Infinity
            : checkInt(opts.inferSchemaLength ?? 100, "inferSchemaLength");
        async function next(n: number) {
          const chunk: string[] = [];
          while (chunk.length < n) {
            const line = await lines.next();
            if (line.done) break;
            chunk.push(line.value);
          }
          return chunk;
        }
        const sample = await next(
          Math.max(opts.hasHeader === false ? 1 : 0, Math.min(max, sampleRows)),
        );
        const config = {
          ...opts,
          skipRows: 0,
          inferSchemaLength: sampleRows === Infinity ? null : sampleRows,
        };
        const initial = readCsv(header + sample.join(""), config);
        const schema = initial.schema;
        return {
          close,
          source: {
            label: "CSV FILE SCAN",
            schema,
            async *read(req) {
              let left = Math.min(max, req.limit ?? Infinity);
              const size = req.batchSize ?? 8192;
              let batch = initial;
              while (left > 0) {
                let data = dataOf(batch);
                if (req.columns) data = project(data, req.columns);
                if (data.height > left) data = slice(data, 0, left);
                if (data.height) {
                  yield data;
                  left -= data.height;
                }
                if (left === 0) break;
                const rows = await next(Math.min(left, size));
                if (!rows.length) break;
                batch = readCsv(header + rows.join(""), {
                  ...config,
                  schema,
                  nRows: undefined,
                });
              }
            },
          },
        };
      } catch (error) {
        await close();
        throw error;
      }
    },
  });
}
export function readCsvFile(path: string, opts?: CsvReadOptions) {
  return scanCsvFile(path, opts).collect();
}
export interface NdjsonFileOptions extends FrameOptions {
  inferSchemaLength?: number | null;
}
export function scanNdjsonFile(path: string, opts: NdjsonFileOptions = {}) {
  return lazy({
    label: "NDJSON FILE SCAN",
    async open(options) {
      const lines = records(path, "", options.signal);
      const close = async () => {
        await lines.return(undefined);
      };
      let number = 0;
      async function next(n: number) {
        const rows: Row[] = [];
        while (rows.length < n) {
          const line = await lines.next();
          if (line.done) break;
          number++;
          if (line.value.trim()) rows.push(parseRecord(line.value, number));
        }
        return rows;
      }
      try {
        const sample =
          opts.inferSchemaLength === null
            ? Infinity
            : checkInt(opts.inferSchemaLength ?? 100, "inferSchemaLength", 1);
        const first = new DataFrame(await next(sample), opts);
        const schema = first.schema;
        return {
          close,
          source: {
            label: "NDJSON FILE SCAN",
            schema,
            async *read(req) {
              const size = req.batchSize ?? 8192;
              let batch = first,
                remaining = req.limit ?? Infinity;
              while (batch.height && remaining > 0) {
                let data = dataOf(batch);
                if (req.columns) data = project(data, req.columns);
                if (data.height > remaining) data = slice(data, 0, remaining);
                yield data;
                remaining -= data.height;
                if (!remaining) break;
                const rows = await next(Math.min(size, remaining));
                if (!rows.length) break;
                for (const row of rows)
                  for (const name of Object.keys(row))
                    if (!Object.hasOwn(schema, name))
                      throw new SchemaError(
                        `NDJSON column "${name}" appears after schema inference`,
                      );
                batch = new DataFrame(rows, { ...opts, schema });
              }
            },
          },
        };
      } catch (error) {
        await close();
        throw error;
      }
    },
  });
}
export function readNdjsonFile(path: string, opts?: NdjsonFileOptions) {
  return scanNdjsonFile(path, opts).collect();
}
async function write(
  path: string,
  contents: AsyncIterable<Uint8Array | string>,
  signal?: AbortSignal,
) {
  const temp = await mkdtemp(join(dirname(path), "." + basename(path) + "-"));
  const file = join(temp, "part");
  try {
    await pipeline(contents, createWriteStream(file), { signal });
    signal?.throwIfAborted();
    await rename(file, path);
  } finally {
    await rm(temp, { recursive: true, force: true });
  }
}
type Input = DataFrame | LazyFrame;
export function writeParquetFile(
  path: string,
  input: Input,
  opts: ParquetWriteOptions & CollectOptions = {},
) {
  return write(path, writeParquetStream(input, opts), opts.signal);
}
export function writeCsvFile(
  path: string,
  input: Input,
  opts: CsvWriteOptions & CollectOptions = {},
) {
  async function* chunks() {
    let first = true;
    const query = "lazy" in input ? input.lazy() : input;
    for await (const batch of query.collectBatches(opts)) {
      yield writeCsv(batch, {
        ...opts,
        includeHeader: first && opts.includeHeader !== false,
        includeBom: first && opts.includeBom,
      });
      first = false;
    }
  }
  return write(path, chunks(), opts.signal);
}
export function writeNdjsonFile(
  path: string,
  input: Input,
  opts: CollectOptions = {},
) {
  async function* chunks() {
    const query = "lazy" in input ? input.lazy() : input;
    for await (const batch of query.collectBatches(opts))
      yield writeNdjson(batch);
  }
  return write(path, chunks(), opts.signal);
}
