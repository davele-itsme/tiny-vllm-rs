use std::time::Instant;

use candle_core::{Device, Result, Tensor};

#[allow(dead_code, reason = "This example reports only the median")]
mod common;

use common::{BenchmarkStats, calculate_stats};

const WARMUP_ITERATIONS: usize = 10;
const BENCHMARK_ITERATIONS: usize = 30;

#[derive(Debug, Clone, Copy)]
enum SynchronizationStrategy {
    PerOperation,
    EndOfBatch,
}

fn run_additions(
    device: &Device,
    mut result: Tensor,
    increment: &Tensor,
    operation_count: usize,
    strategy: SynchronizationStrategy,
) -> Result<Tensor> {
    for _ in 0..operation_count {
        result = result.add(increment)?;
        if matches!(strategy, SynchronizationStrategy::PerOperation) {
            device.synchronize()?;
        }
    }

    if matches!(strategy, SynchronizationStrategy::EndOfBatch) {
        device.synchronize()?;
    }

    Ok(result)
}

fn benchmark_synchronization(
    device: &Device,
    element_count: usize,
    operation_count: usize,
    strategy: SynchronizationStrategy,
) -> Result<BenchmarkStats> {
    let input = Tensor::full(1.0f32, element_count, device)?;
    let increment = Tensor::full(2.0f32, element_count, device)?;
    let expected = 1.0 + 2.0 * operation_count as f32;
    let mut samples = Vec::with_capacity(BENCHMARK_ITERATIONS);

    for _ in 0..WARMUP_ITERATIONS {
        run_additions(device, input.clone(), &increment, operation_count, strategy)?;
    }

    for _ in 0..BENCHMARK_ITERATIONS {
        let initial = input.clone();
        device.synchronize()?;
        let start = Instant::now();
        let result = run_additions(device, initial, &increment, operation_count, strategy)?;
        let elapsed = start.elapsed();

        let values = result.to_vec1::<f32>()?;
        if !values.iter().all(|&value| value == expected) {
            candle_core::bail!(
                "{strategy:?} produced an incorrect result for {element_count} elements and {operation_count} additions (expected {expected})"
            );
        }
        samples.push(elapsed);
    }

    Ok(calculate_stats(&samples).expect("benchmark collects samples"))
}

fn main() -> Result<()> {
    const ELEMENT_COUNTS: [usize; 3] = [1_000, 100_000, 1_000_000];
    const OPERATION_COUNTS: [usize; 2] = [10, 100];

    let cpu = Device::Cpu;
    let metal = Device::new_metal(0)?;

    for device in [&cpu, &metal] {
        println!("{device:?} (median times in µs)");
        println!(
            "{:>10} {:>10} {:>14} {:>14} {:>14} {:>14} {:>9}",
            "Elements",
            "Additions",
            "Per-op total",
            "Per-op / add",
            "Batch total",
            "Batch / add",
            "Speedup"
        );

        for element_count in ELEMENT_COUNTS {
            for operation_count in OPERATION_COUNTS {
                let per_operation = benchmark_synchronization(
                    device,
                    element_count,
                    operation_count,
                    SynchronizationStrategy::PerOperation,
                )?;
                let end_of_batch = benchmark_synchronization(
                    device,
                    element_count,
                    operation_count,
                    SynchronizationStrategy::EndOfBatch,
                )?;

                let per_op_micros = per_operation.median.as_secs_f64() * 1_000_000.0;
                let batch_micros = end_of_batch.median.as_secs_f64() * 1_000_000.0;
                let additions = operation_count as f64;
                let speedup = per_op_micros / batch_micros;

                println!(
                    "{element_count:>10} {operation_count:>10} {per_op_micros:>14.2} {:>14.2} \
                     {batch_micros:>14.2} {:>14.2} {speedup:>8.2}x",
                    per_op_micros / additions,
                    batch_micros / additions,
                );
            }
        }
        println!();
    }

    Ok(())
}
