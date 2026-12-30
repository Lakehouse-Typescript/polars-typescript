import { execFileSync } from "node:child_process";
import { mkdtempSync, writeFileSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import assert from "node:assert/strict";
const cwd = mkdtempSync(join(tmpdir(), "polars-package-"));
const run = (cmd, args, dir = cwd) =>
  execFileSync(cmd, args, {
    cwd: dir,
    encoding: "utf8",
    stdio: ["ignore", "pipe", "inherit"],
  });
try {
  const tarball = run(
    "npm",
    ["pack", "--silent", "--pack-destination", cwd],
    process.cwd(),
  )
    .trim()
    .split("\n")
    .at(-1);
  writeFileSync(
    join(cwd, "package.json"),
    JSON.stringify({ private: true, type: "module" }),
  );
  run("npm", [
    "install",
    "--offline",
    "--ignore-scripts",
    "--no-fund",
    "--no-audit",
    join(cwd, tarball),
  ]);
  const pkg = join(cwd, "node_modules", "polars-typescript");
  const check = readFileSync("test/types.ts", "utf8")
    .replace("../src/index.js", "polars-typescript")
    .replace("../src/node.js", "polars-typescript/node");
  writeFileSync(join(cwd, "consumer.ts"), check);
  run(resolve("node_modules/.bin/tsc"), [
    "--strict",
    "--target",
    "ES2022",
    "--module",
    "NodeNext",
    "--noEmit",
    "consumer.ts",
  ]);
  const orders = run(process.execPath, [join(pkg, "examples", "orders.mjs")]);
  assert.equal(
    orders,
    "region,orders,units,revenue\nEast,2,6,42\nWest,2,4,23\n",
  );
  for (const file of ["README.md", "GUIDE.md"]) {
    const markdown = readFileSync(join(pkg, file), "utf8");
    const snippets = [...markdown.matchAll(/```js\n([\s\S]*?)```/g)];
    assert.ok(snippets.length);
    for (const [, source] of snippets) {
      const result = run(process.execPath, [
        "--input-type=module",
        "-e",
        source,
      ]);
      if (file === "README.md") assert.equal(result, orders);
    }
  }
  assert.equal(
    readFileSync(join(cwd, "totals.csv"), "utf8"),
    "region,revenue\nEast,25\nWest,15\n",
  );
  const readings = run(process.execPath, [
    join(pkg, "examples", "readings.mjs"),
  ]);
  assert.equal(
    readings,
    "sensor,at,value,average\nnorth,1,11,11\nnorth,2,15,13\nnorth,3,13,14\nsouth,1,8,8\nsouth,2,10,9\n",
  );
  run(process.execPath, [
    "--input-type=module",
    "-e",
    `
  import {readCsv} from "polars-typescript";
  import {writeParquetFile,readParquetFile} from "polars-typescript/node";
  import assert from "node:assert/strict";
  const df=readCsv("id\\n9007199254740993");
  await writeParquetFile("check.parquet",df);
  assert.equal((await readParquetFile("check.parquet")).item(),9007199254740993n);
 `,
  ]);
  console.log(
    "Installed " +
      tarball +
      " in a clean project. TypeScript, both examples, documentation snippets and the Node file adapter passed.",
  );
} finally {
  rmSync(cwd, { recursive: true, force: true });
}
