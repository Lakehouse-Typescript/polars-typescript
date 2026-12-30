import { DataFrame, col, scanParquet, writeParquet } from "polars-typescript";

const readings = new DataFrame({
  sensor: ["north", "south", "north", "south", "north"],
  at: [1, 1, 2, 2, 3],
  value: [11, 8, 15, 10, 13],
});
const query = scanParquet(writeParquet(readings))
  .withColumns(
    col("value")
      .rollingMean(2, { minSamples: 1 })
      .over("sensor", { orderBy: "at" })
      .alias("average"),
  )
  .sort(["sensor", "at"]);
const result = await query.collect({ batchSize: 2 });
process.stdout.write(result.writeCsv());
