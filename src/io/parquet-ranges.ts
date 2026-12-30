import {
  readParquetLayout,
  type ParquetFileLayout,
  type ParquetMetadataOptions,
  type ParquetReadLimits,
  type RangeFile,
} from "parquet-typescript";
import { ComputeError } from "../core/types.js";

interface Range {
  start: number;
  end: number;
  bytes: Uint8Array;
}

// A decoder can request the same metadata again or include it in a wider
// opening window. Fetch just the gaps, keeping data pages out of the cache.
function reuseLayout(file: RangeFile, saved: Range[]): RangeFile {
  saved.sort((a, b) => a.start - b.start);
  return {
    size: file.size,
    async read(offset, length, signal) {
      signal?.throwIfAborted();
      if (!saved.length) return file.read(offset, length, signal);
      const end = offset + length;
      const spans = saved.filter((s) => s.start < end && s.end > offset);
      if (!spans.length) {
        saved = [];
        return file.read(offset, length, signal);
      }
      const first = spans[0];
      if (first.start <= offset && first.end >= end)
        return first.bytes.subarray(offset - first.start, end - first.start);
      const out = new Uint8Array(length);
      let pos = offset;
      async function fill(until: number) {
        if (pos >= until) return;
        const bytes = await file.read(pos, until - pos, signal);
        if (bytes.byteLength !== until - pos)
          throw new ComputeError("Incomplete Parquet range read");
        out.set(bytes, pos - offset);
        pos = until;
      }
      for (const span of spans) {
        if (span.end <= pos) continue;
        if (span.start > pos) await fill(span.start);
        const stop = Math.min(end, span.end);
        out.set(
          span.bytes.subarray(pos - span.start, stop - span.start),
          pos - offset,
        );
        pos = stop;
      }
      if (pos < end) await fill(end);
      return out;
    },
  };
}

export async function openLayout(
  input: Uint8Array | ArrayBuffer | RangeFile,
  signal?: AbortSignal,
  readLimits?: ParquetReadLimits,
): Promise<{ file: RangeFile; tree: ParquetFileLayout["tree"] }> {
  const options: ParquetMetadataOptions = { signal, readLimits };
  if (!("read" in input)) {
    const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
    const file: RangeFile = {
      size: bytes.byteLength,
      async read(offset, length, active) {
        active?.throwIfAborted();
        return bytes.subarray(offset, offset + length);
      },
    };
    return { file, tree: (await readParquetLayout(file, options)).tree };
  }
  const saved: Range[] = [];
  let budget = readLimits?.readAheadBufferBytes ?? 1024 * 1024;
  const { tree } = await readParquetLayout(
    {
      size: input.size,
      async read(offset, length, active) {
        const bytes = await input.read(offset, length, active);
        if (length <= budget && bytes.byteLength === length) {
          // A reader can reuse its own scratch buffer after this request.
          saved.push({
            start: offset,
            end: offset + length,
            bytes: new Uint8Array(bytes),
          });
          budget -= length;
        }
        return bytes;
      },
    },
    options,
  );
  return { tree, file: reuseLayout(input, saved) };
}
