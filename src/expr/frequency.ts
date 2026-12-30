import { type Value, Struct, uniqueNames } from "../core/types.js";
import { key } from "../core/values.js";
import { type Vector, type Kernel, derive } from "./kernel.js";
export interface ValueCountsOptions {
  sort?: boolean;
  normalize?: boolean;
  name?: string;
}
function counts(values: Vector) {
  const entries = new Map<string, { value: Value; count: number }>();
  for (const value of values) {
    const id = key(value),
      entry = entries.get(id);
    if (entry) entry.count++;
    else entries.set(id, { value, count: 1 });
  }
  return [...entries.values()];
}
export function modes(values: Vector) {
  const entries = counts(values);
  const max = entries.reduce((n, x) => Math.max(n, x.count), 0);
  return entries.filter((x) => x.count === max).map((x) => x.value);
}
export function valueCounts(k: Kernel, options: ValueCountsOptions) {
  const name = options.name ?? (options.normalize ? "proportion" : "count");
  uniqueNames([k.name, name]);
  const dtype = Struct({
    [k.name]: k.dtype,
    [name]: options.normalize ? "Float64" : "UInt32",
  });
  return derive(
    [k],
    dtype,
    (ctx) => {
      const values = k.run(ctx),
        entries = counts(values);
      if (options.sort) entries.sort((a, b) => b.count - a.count);
      return entries.map(({ value, count }) => ({
        [k.name]: value,
        [name]: options.normalize ? count / values.length : count,
      }));
    },
    { local: false, scalar: false },
  );
}
