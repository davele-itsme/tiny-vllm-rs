use std::time::Instant;

use candle_core::{Device, Result, Tensor};

mod common;

use common::{BenchmarkStats, calculate_stats};

const WARMUP_ITERATIONS: usize = 10;
const BENCHMARK_ITERATIONS: usize = 30;

#[derive(Debug)]
struct BenchmarkResult {
    element_count: usize,
    unsynchronized: BenchmarkStats,
    synchronized: BenchmarkStats,
    with_readback: BenchmarkStats,
}

fn benchmark_vector_addition(device: &Device, element_count: usize) -> Result<BenchmarkResult> {
    let left = Tensor::full(1.0f32, element_count, device)?;
    let right = Tensor::full(2.0f32, element_count, device)?;

    let mut unsynchronized = Vec::with_capacity(BENCHMARK_ITERATIONS);
    let mut synchronized = Vec::with_capacity(BENCHMARK_ITERATIONS);
    let mut with_readback = Vec::with_capacity(BENCHMARK_ITERATIONS);

    for _ in 0..WARMUP_ITERATIONS {
        left.add(&right)?;
    }
    device.synchronize()?;

    for _ in 0..BENCHMARK_ITERATIONS {
        device.synchronize()?;
        let start = Instant::now();
        let sum = left.add(&right)?;
        let elapsed = start.elapsed();
        device.synchronize()?;

        drop(sum);
        unsynchronized.push(elapsed);
    }

    for _ in 0..BENCHMARK_ITERATIONS {
        device.synchronize()?;
        let start = Instant::now();
        let sum = left.add(&right)?;
        device.synchronize()?;
        let elapsed = start.elapsed();

        drop(sum);
        synchronized.push(elapsed);
    }

    for _ in 0..BENCHMARK_ITERATIONS {
        device.synchronize()?;
        let start = Instant::now();
        let sum = left.add(&right)?;
        let values = sum.to_vec1::<f32>()?;
        let elapsed = start.elapsed();

        if !values.iter().all(|&value| value == 3.0) {
            candle_core::bail!(
                "vector addition produced an incorrect result for {element_count} elements"
            );
        }

        with_readback.push(elapsed);
    }

    Ok(BenchmarkResult {
        element_count,
        unsynchronized: calculate_stats(&unsynchronized).expect("benchmark collects samples"),
        synchronized: calculate_stats(&synchronized).expect("benchmark collects samples"),
        with_readback: calculate_stats(&with_readback).expect("benchmark collects samples"),
    })
}

fn print_result(device: &Device, result: &BenchmarkResult) {
    println!("{device:?}, {} elements (µs)", result.element_count);
    println!(
        "  {:<15} {:>12} {:>12} {:>12} {:>12}",
        "Variant", "Min", "Max", "Mean", "Median"
    );
    for (label, stats) in [
        ("Unsynchronized", &result.unsynchronized),
        ("Synchronized", &result.synchronized),
        ("With readback", &result.with_readback),
    ] {
        println!(
            "  {label:<15} {:>12.2} {:>12.2} {:>12.2} {:>12.2}",
            stats.min.as_secs_f64() * 1_000_000.0,
            stats.max.as_secs_f64() * 1_000_000.0,
            stats.mean.as_secs_f64() * 1_000_000.0,
            stats.median.as_secs_f64() * 1_000_000.0
        );
    }
}

fn main() -> Result<()> {
    const ELEMENT_COUNTS: [usize; 4] = [1_000, 100_000, 1_000_000, 10_000_000];

    let cpu = Device::Cpu;
    let metal = Device::new_metal(0)?;

    for device in [&cpu, &metal] {
        for element_count in ELEMENT_COUNTS {
            let result = benchmark_vector_addition(device, element_count)?;
            print_result(device, &result);
        }
    }

    Ok(())
}
